// SPDX-License-Identifier: Apache-2.0
//! The CUDA engine: kernel compilation, buffer allocation and device
//! primitives (launch, GEMM, reductions, transfers).

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use cudarc::cublas::{result as blas, sys as blas_sys, CudaBlas};
use cudarc::driver::{result as drv, CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use crate::model::Layout;
use crate::training::TrainState;

use super::*;

/// Kernel source (CUDA C++), compiled for the device at start-up.
const KERNELS: &str = include_str!("kernels.cu");

/// Parameters, gradient, AdamW moments and activations for a fixed batch
/// resident on one CUDA device.
pub struct GpuEngine {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) blas: CudaBlas,
    pub(super) kernels: HashMap<&'static str, CudaFunction>,
    pub(super) layout: Layout,
    pub(super) batch: usize,
    pub(super) p: Buf<f32>,
    pub(super) g: Buf<f32>,
    pub(super) m: Buf<f32>,
    pub(super) v: Buf<f32>,
    pub(super) mask: Buf<f32>,
    pub(super) a: Acts,
    pub(super) engine_bytes: u64,
}

impl fmt::Debug for GpuEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuEngine").field("batch", &self.batch).field("engine_bytes", &self.engine_bytes).finish_non_exhaustive()
    }
}

impl GpuEngine {
    /// Compiles the kernels, uploads `state` and allocates every buffer for
    /// `batch` sequences of the model context on device `ordinal`.
    pub fn new(layout: &Layout, batch: usize, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        libraries_present()?;
        let c = layout.config;
        if batch == 0 || state.params.len() != layout.total {
            return Err(GpuError("batch must be positive and the state must match the layout".into()));
        }
        let ctx = CudaContext::new(ordinal).map_err(err)?;
        // SAFETY: the engine uses one stream only, so cross-stream event
        // tracking is not needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.default_stream();
        let (major, minor) = ctx.compute_capability().map_err(err)?;
        let ptx = compile_ptx_with_opts(
            KERNELS,
            CompileOptions {
                fmad: Some(true),
                prec_div: Some(true),
                prec_sqrt: Some(true),
                ftz: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(|e| GpuError(format!("kernel compilation failed: {e:?}")))?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let mut kernels = HashMap::new();
        for name in KERNEL_NAMES {
            kernels.insert(name, module.load_function(name).map_err(err)?);
        }
        let blas = CudaBlas::new(stream.clone()).map_err(err)?;
        // SAFETY: valid handle owned by `blas`. Default math: FP32 SGEMM
        // without TF32 tensor-op conversion.
        unsafe { blas_sys::cublasSetMathMode(*blas.handle(), blas_sys::cublasMath_t::CUBLAS_DEFAULT_MATH) }.result().map_err(err)?;

        let (b, t, d, l, h, ff, vocab) = (batch, c.ctx, c.d_model, c.n_layer, c.n_head, c.d_ff, c.vocab);
        let n = b * t;
        let total = layout.total;
        let chunks = n.div_ceil(ROWS_PER_CHUNK);
        let widest = (3 * d).max(ff);
        let mut bytes = 0u64;
        let mut zeros = |len: usize| -> Result<Buf<f32>, GpuError> {
            bytes += 4 * len.max(1) as u64;
            Ok(Buf::new(stream.alloc_zeros::<f32>(len.max(1)).map_err(err)?, &stream))
        };
        let a = Acts {
            x: zeros((l + 1) * n * d)?,
            ln1: zeros(l * n * d)?,
            mean1: zeros(l * n)?,
            rstd1: zeros(l * n)?,
            q: zeros(l * n * d)?,
            k: zeros(l * n * d)?,
            v: zeros(l * n * d)?,
            att: zeros(l * b * h * t * t)?,
            y: zeros(l * n * d)?,
            xmid: zeros(l * n * d)?,
            ln2: zeros(l * n * d)?,
            mean2: zeros(l * n)?,
            rstd2: zeros(l * n)?,
            fcpre: zeros(l * n * ff)?,
            fcact: zeros(l * n * ff)?,
            lnf: zeros(n * d)?,
            meanf: zeros(n)?,
            rstdf: zeros(n)?,
            qkv: zeros(n * 3 * d)?,
            yh: zeros(n * d)?,
            logits: zeros(n * vocab)?,
            losses: zeros(n)?,
            dx: zeros(n * d)?,
            dxmid: zeros(n * d)?,
            dln: zeros(n * d)?,
            dy: zeros(n * d)?,
            dyh: zeros(n * d)?,
            dqh: zeros(n * d)?,
            dkh: zeros(n * d)?,
            dvh: zeros(n * d)?,
            datt: zeros(b * h * t * t)?,
            dfc: zeros(n * ff)?,
            dqkv: zeros(n * 3 * d)?,
            part: zeros(chunks * widest)?,
            part2: zeros(chunks * d)?,
            norm_part: Buf::new(stream.alloc_zeros::<f64>(total.div_ceil(NORM_CHUNK)).map_err(err)?, &stream),
            ids: Buf::new(stream.alloc_zeros::<u32>(n).map_err(err)?, &stream),
            targets: Buf::new(stream.alloc_zeros::<u32>(n).map_err(err)?, &stream),
            tok_start: Buf::new(stream.alloc_zeros::<u32>(vocab + 1).map_err(err)?, &stream),
            tok_order: Buf::new(stream.alloc_zeros::<u32>(n).map_err(err)?, &stream),
        };
        let g = zeros(total)?;
        bytes += 8 * total.div_ceil(NORM_CHUNK) as u64 + 4 * (3 * n + vocab + 1) as u64;
        let upload = |host: &[f32]| -> Result<Buf<f32>, GpuError> { Ok(Buf::new(stream.clone_htod(host).map_err(err)?, &stream)) };
        let p = upload(&state.params)?;
        let m = upload(&state.m)?;
        let v = upload(&state.v)?;
        let mask = upload(&layout.decay_mask())?;
        bytes += 16 * total as u64;
        stream.synchronize().map_err(err)?;
        Ok(Self { ctx, stream, blas, kernels, layout: layout.clone(), batch, p, g, m, v, mask, a, engine_bytes: bytes })
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    /// cuBLAS version as reported by the loaded library (e.g. 120804).
    pub fn cublas_version(&self) -> Result<i32, GpuError> {
        let mut version = 0;
        // SAFETY: valid handle; `version` is a live out-parameter.
        unsafe { blas_sys::cublasGetVersion_v2(*self.blas.handle(), &mut version) }.result().map_err(err)?;
        Ok(version)
    }

    pub fn memory(&self) -> Result<DeviceMemory, GpuError> {
        let (free, total) = self.ctx.mem_get_info().map_err(err)?;
        Ok(DeviceMemory { engine_bytes: self.engine_bytes, device_free_bytes: free as u64, device_total_bytes: total as u64 })
    }

    pub(super) fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
        let mut builder = self.stream.launch_builder(&self.kernels[name]);
        for arg in args {
            match arg {
                A::P(v) => builder.arg(v),
                A::I(v) => builder.arg(v),
                A::L(v) => builder.arg(v),
                A::F(v) => builder.arg(v),
            };
        }
        // SAFETY: each call site passes exactly the kernel's parameter list
        // (types and order), and every pointer addresses a live engine buffer
        // large enough for the launch geometry.
        unsafe { builder.launch(cfg) }.map_err(err)?;
        Ok(())
    }

    /// Row-major `C[m×n] = alpha·op(A)·op(B) + beta·C` for `batch` matrices.
    /// Each operand is (address, row-major leading dimension, batch stride);
    /// `op` transposes the stored matrix when its flag is set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(&self, ta: bool, tb: bool, (m, n, k): (usize, usize, usize), a: (u64, usize, usize), b: (u64, usize, usize), c: (u64, usize, usize), batch: usize, alpha: f32, beta: f32) -> Result<(), GpuError> {
        use blas_sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
        let op = |t: bool| if t { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let i = |v: usize| i32::try_from(v).expect("GEMM dimension exceeds i32");
        // Column-major view of row-major storage: C^T = op(B)^T · op(A)^T.
        // SAFETY: the shapes, leading dimensions and strides describe ranges
        // inside live engine buffers; alpha and beta are host scalars
        // (default host pointer mode).
        unsafe {
            blas::sgemm_strided_batched(
                *self.blas.handle(),
                op(tb),
                op(ta),
                i(n),
                i(m),
                i(k),
                &alpha,
                b.0 as *const f32,
                i(b.1),
                b.2 as i64,
                a.0 as *const f32,
                i(a.1),
                a.2 as i64,
                &beta,
                c.0 as *mut f32,
                i(c.1),
                c.2 as i64,
                i(batch),
            )
        }
        .map_err(err)
    }

    /// `out[j] += Σ_rows y[row][j]` in fixed order.
    pub(super) fn colsum_into(&self, out: u64, y: u64, rows: usize, n: usize) -> Result<(), GpuError> {
        let chunks = rows.div_ceil(ROWS_PER_CHUNK);
        let part = self.a.part.at(0);
        self.launch("colsum_partial", per_row(chunks), &[A::P(part), A::P(y), int(rows), int(n), int(ROWS_PER_CHUNK)])?;
        self.launch("sum_chunks", grid(n), &[A::P(out), A::P(part), int(chunks), int(n)])
    }

    /// `dx += ∂/∂x` and gain/bias gradients for a LayerNorm whose gain is at
    /// parameter offset `gain` (bias directly after it).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layernorm_backward(&self, dx: u64, dy: u64, x: u64, gain: usize, mean: u64, rstd: u64, rows: usize) -> Result<(), GpuError> {
        let d = self.layout.config.d_model;
        self.launch("layernorm_bwd_dx", per_row(rows), &[A::P(dx), A::P(dy), A::P(x), A::P(self.p.at(gain)), A::P(mean), A::P(rstd), int(d)])?;
        let chunks = rows.div_ceil(ROWS_PER_CHUNK);
        let (pg, pb) = (self.a.part.at(0), self.a.part2.at(0));
        self.launch("ln_param_partial", per_row(chunks), &[A::P(pg), A::P(pb), A::P(dy), A::P(x), A::P(mean), A::P(rstd), int(rows), int(d), int(ROWS_PER_CHUNK)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.g.at(gain)), A::P(pg), int(chunks), int(d)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.g.at(gain + d)), A::P(pb), int(chunks), int(d)])
    }

    pub(super) fn upload_u32(&self, buf: &Buf<u32>, host: &[u32]) -> Result<(), GpuError> {
        // SAFETY: `buf` holds at least `host.len()` elements. The copy is
        // queued on our stream and `host` stays alive until the stream is
        // synchronized at the end of `gradients`.
        unsafe { drv::memcpy_htod_async(buf.ptr, host, self.stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn zero(&self, ptr: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: `ptr..ptr + 4·len` lies inside a live engine buffer.
        unsafe { drv::memset_d8_async(ptr, 0, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn copy(&self, dst: u64, src: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: both ranges lie inside distinct live engine buffers.
        unsafe { drv::memcpy_dtod_async(dst, src, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn download<T>(&self, src: u64, out: &mut [T]) -> Result<(), GpuError> {
        // SAFETY: `src` addresses at least `out.len()` elements of `T`; the
        // stream is synchronized before `out` is read.
        unsafe { drv::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }.map_err(err)?;
        self.stream.synchronize().map_err(err)
    }
}
