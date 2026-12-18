// SPDX-License-Identifier: Apache-2.0
//! Kernel names, launch geometry, kernel arguments, and the compilation and
//! launch of NVRTC kernels.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use super::{err, GpuError};

pub(super) const KERNEL_NAMES: [&str; 18] = [
    "embed",
    "layernorm_fwd",
    "layernorm_bwd_dx",
    "ln_param_partial",
    "colsum_partial",
    "sum_chunks",
    "bias_rows",
    "gelu_fwd",
    "gelu_bwd",
    "split_cols",
    "merge_cols",
    "causal_softmax",
    "softmax_bwd",
    "xent",
    "embed_bwd_tok",
    "embed_bwd_pos",
    "sumsq_partial",
    "adamw",
];

/// Threads per block; the reductions need a power of two.
pub(super) const BLOCK: u32 = 256;
/// Rows per partial sum in column reductions (bias and LayerNorm gradients).
pub(super) const ROWS_PER_CHUNK: usize = 64;
/// Elements per partial sum of the gradient norm.
pub(super) const NORM_CHUNK: usize = 1 << 16;

pub(super) fn grid(count: usize) -> LaunchConfig {
    let blocks = count.div_ceil(BLOCK as usize).clamp(1, 65_535) as u32;
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

pub(super) fn per_row(rows: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

/// Kernel argument (pointers are raw device addresses).
#[derive(Clone, Copy)]
pub(super) enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

pub(super) fn int(v: usize) -> A {
    A::I(i32::try_from(v).expect("dimension exceeds i32"))
}

pub(super) fn long(v: usize) -> A {
    A::L(v as i64)
}

/// Compiles each source for the device of `ctx` with extra NVRTC `options`
/// (such as `-DHD=64`), in IEEE FP32 (no flush-to-zero, exact division and
/// square root) with fused multiply-adds, and loads the kernels it names.
pub(super) fn compile(ctx: &Arc<CudaContext>, sources: &[(&str, &[&'static str])], options: &[String]) -> Result<HashMap<&'static str, CudaFunction>, GpuError> {
    let (major, minor) = ctx.compute_capability().map_err(err)?;
    let mut options = options.to_vec();
    options.push(format!("--gpu-architecture=compute_{major}{minor}"));
    let mut kernels = HashMap::new();
    for &(source, names) in sources {
        let opts = CompileOptions { fmad: Some(true), prec_div: Some(true), prec_sqrt: Some(true), ftz: Some(false), options: options.clone(), ..Default::default() };
        let ptx = compile_ptx_with_opts(source, opts).map_err(|e| GpuError(format!("kernel compilation failed: {e:?}")))?;
        let module = ctx.load_module(ptx).map_err(err)?;
        for &name in names {
            kernels.insert(name, module.load_function(name).map_err(err)?);
        }
    }
    Ok(kernels)
}

/// Queues kernel `f` on `stream`. Callers pass exactly the kernel's
/// parameter list (types and order), with every pointer addressing a live
/// buffer large enough for the launch geometry.
pub(super) fn launch(stream: &CudaStream, f: &CudaFunction, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
    let mut builder = stream.launch_builder(f);
    for arg in args {
        match arg {
            A::P(v) => builder.arg(v),
            A::I(v) => builder.arg(v),
            A::L(v) => builder.arg(v),
            A::F(v) => builder.arg(v),
        };
    }
    // SAFETY: the arguments match the kernel's parameters and address live
    // buffers, as every caller guarantees (see above).
    unsafe { builder.launch(cfg) }.map_err(err)?;
    Ok(())
}
