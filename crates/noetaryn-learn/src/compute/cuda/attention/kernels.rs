// SPDX-License-Identifier: Apache-2.0
//! Compiles the attention kernels for one head dimension, with or without
//! attention holes (isolated trace steps, model/steps.rs), and launches them.

use std::sync::Arc;

use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use super::*;

/// Kernel sources: shared fragments first, then the kernels that use them.
const SOURCES: [&str; 3] = [include_str!("fragments.cu"), include_str!("forward.cu"), include_str!("backward.cu")];
/// Rows of a key tile, and of a backward query tile (`TILE` in fragments.cu).
const TILE: usize = 64;
/// Threads of a backward block (`THREADS` in fragments.cu).
const THREADS: u32 = 128;
/// Threads of a forward block (`FWD_THREADS`); each warp owns 16 query rows.
const FWD_THREADS: u32 = 256;
/// Threads of a block of `attn_delta`: one warp per (row, head).
const DELTA_THREADS: u32 = 256;

/// Sequences, positions per sequence and heads of one attention call.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub batch: usize,
    pub ctx: usize,
    pub heads: usize,
}

/// Device addresses of one layer's attention tensors. BF16, row-major:
/// `qkv` and `dqkv` `[B·T, 3D]` (queries, keys, values), `y` and `dy`
/// `[B·T, D]`. FP32: `lse` and `delta` `[B, H, T]`. With holes, `holes`
/// holds `[B·T]` pairs of u32: the first key a query skips and the key after
/// the last, as window indices, without excluding the query itself; otherwise 0.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tensors {
    pub qkv: u64,
    pub holes: u64,
    pub y: u64,
    pub lse: u64,
    pub dy: u64,
    pub delta: u64,
    pub dqkv: u64,
}

/// The attention kernels compiled for one head dimension.
pub struct Attention {
    stream: Arc<CudaStream>,
    head_dim: usize,
    holes: bool,
    forward: CudaFunction,
    delta: CudaFunction,
    keys_values: CudaFunction,
    queries: CudaFunction,
}

impl std::fmt::Debug for Attention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Attention").field("head_dim", &self.head_dim).field("holes", &self.holes).finish_non_exhaustive()
    }
}

/// Bytes of one shared `TILE × (head_dim + 8)` BF16 tile.
fn tile_bytes(head_dim: usize) -> usize {
    TILE * (head_dim + 8) * 2
}

/// Shared memory of `attn_bwd_kv`, the largest: five tiles and four rows of FP32 values.
fn keys_values_bytes(head_dim: usize) -> usize {
    5 * tile_bytes(head_dim) + 4 * TILE * 4
}

impl Attention {
    /// Compiles the kernels for `head_dim` (a multiple of 16, at most 128)
    /// on the device of `stream`, masking each query's hole when `holes`;
    /// they need BF16 tensor cores (compute capability 8.0 or newer).
    pub fn new(stream: Arc<CudaStream>, head_dim: usize, holes: bool) -> Result<Self, GpuError> {
        if head_dim == 0 || !head_dim.is_multiple_of(16) || head_dim > 128 {
            return Err(GpuError(format!("attention head dimension {head_dim} is not a multiple of 16 in 16..=128")));
        }
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability().map_err(err)?;
        if major < 8 {
            return Err(GpuError(format!("attention kernels need compute capability 8.0 or newer, device has {major}.{minor}")));
        }
        let optin = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).map_err(err)?;
        if keys_values_bytes(head_dim) > optin as usize {
            return Err(GpuError(format!("attention with head dimension {head_dim} needs {} bytes of shared memory per block, device allows {optin}", keys_values_bytes(head_dim))));
        }
        let ptx = compile_ptx_with_opts(
            SOURCES.concat(),
            CompileOptions {
                fmad: Some(true),
                prec_div: Some(true),
                prec_sqrt: Some(true),
                ftz: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}"), format!("-DHD={head_dim}"), format!("-DHOLES={}", u8::from(holes))],
                ..Default::default()
            },
        )
        .map_err(|e| GpuError(format!("attention kernel compilation failed: {e:?}")))?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let load = |name: &str| module.load_function(name).map_err(err);
        let (forward, delta, keys_values, queries) = (load("attn_fwd")?, load("attn_delta")?, load("attn_bwd_kv")?, load("attn_bwd_q")?);
        for (f, bytes) in [(&forward, 4 * tile_bytes(head_dim)), (&keys_values, keys_values_bytes(head_dim)), (&queries, 4 * tile_bytes(head_dim))] {
            f.set_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32).map_err(err)?;
        }
        Ok(Self { stream, head_dim, holes, forward, delta, keys_values, queries })
    }

    /// One block of `threads` per (tile of `rows` positions, head, sequence).
    fn tiles(&self, s: Shape, rows: usize, threads: u32, bytes: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (s.ctx.div_ceil(rows) as u32, s.heads as u32, s.batch as u32), block_dim: (threads, 1, 1), shared_mem_bytes: bytes as u32 }
    }

    /// `(T, H, c, 1/√HD)` kernel arguments; `c = log2(e)/√HD` scales scores to base-2 exponents.
    fn scalars(&self, s: Shape) -> (i32, i32, f32, f32) {
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let i = |v: usize| i32::try_from(v).expect("attention dimension exceeds i32");
        (i(s.ctx), i(s.heads), (std::f64::consts::LOG2_E * scale) as f32, scale as f32)
    }

    /// Writes `y` and `lse` from `qkv`.
    ///
    /// # Safety
    /// Every address in `x` used here must point at a live device buffer of
    /// the documented size for `s` and this head dimension.
    pub unsafe fn forward(&self, s: Shape, x: &Tensors) -> Result<(), GpuError> {
        let (t, h, c, _) = self.scalars(s);
        let mut b = self.stream.launch_builder(&self.forward);
        b.arg(&x.qkv).arg(&x.y).arg(&x.lse).arg(&x.holes).arg(&t).arg(&h).arg(&c);
        let rows = FWD_THREADS as usize / 2;
        // SAFETY: the parameter list matches attn_fwd; the caller guarantees the buffers.
        unsafe { b.launch(self.tiles(s, rows, FWD_THREADS, 4 * tile_bytes(self.head_dim))) }.map_err(err)?;
        Ok(())
    }

    /// Writes `dqkv` from `qkv`, `y`, `dy` and `lse`, using `delta` as scratch.
    ///
    /// # Safety
    /// As for [`Attention::forward`]; `y` and `lse` must hold the forward
    /// pass's results for this `qkv`.
    pub unsafe fn backward(&self, s: Shape, x: &Tensors) -> Result<(), GpuError> {
        let (t, h, c, scale) = self.scalars(s);
        let warps = s.batch * s.ctx * s.heads;
        let blocks = u32::try_from(warps.div_ceil(DELTA_THREADS as usize / 32)).expect("attention rows exceed the grid");
        let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (DELTA_THREADS, 1, 1), shared_mem_bytes: 0 };
        let warps = warps as i64;
        let mut b = self.stream.launch_builder(&self.delta);
        b.arg(&x.y).arg(&x.dy).arg(&x.delta).arg(&t).arg(&h).arg(&warps);
        // SAFETY: the parameter list matches attn_delta; the caller guarantees the buffers.
        unsafe { b.launch(cfg) }.map_err(err)?;
        for (f, bytes) in [(&self.keys_values, keys_values_bytes(self.head_dim)), (&self.queries, 4 * tile_bytes(self.head_dim))] {
            let mut b = self.stream.launch_builder(f);
            b.arg(&x.qkv).arg(&x.dy).arg(&x.lse).arg(&x.delta).arg(&x.holes).arg(&x.dqkv).arg(&t).arg(&h).arg(&c).arg(&scale);
            // SAFETY: the parameter lists of attn_bwd_kv and attn_bwd_q match; the caller guarantees the buffers.
            unsafe { b.launch(self.tiles(s, TILE, THREADS, bytes)) }.map_err(err)?;
        }
        Ok(())
    }
}
