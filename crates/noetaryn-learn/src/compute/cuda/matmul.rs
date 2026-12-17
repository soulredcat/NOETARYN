// SPDX-License-Identifier: Apache-2.0
//! Dense matrix products on a CUDA device in two numerical formats:
//! - FP32: cuBLAS SGEMM without tensor-op conversion. This is the format of
//!   the registered G1, G1b and R1 experiments.
//! - BF16: tensor-core GEMM. Inputs are rounded to bfloat16 (round to
//!   nearest even); products accumulate in FP32 and the output is FP32.
//!
//! [`measure`] runs both formats on the same row-major operands. It reports
//! each format's throughput and its error against an FP64 host computation
//! of sampled output entries, which is the evidence the mixed-precision
//! engine of docs/phases/B1.md is designed from. [`Bf16Gemm`] is that engine's
//! matrix-product primitive.

use std::sync::Arc;
use std::time::Instant;

use cudarc::cublas::{result as blas, sys as blas_sys, CudaBlas};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use serde::Serialize;

use super::{err, libraries_present, GpuError};
use crate::support::rng::Rng;

const CONVERT: &str = r#"
// FP32 -> bfloat16, round to nearest even; NaN stays a quiet NaN.
extern "C" __global__ void f32_to_bf16(unsigned short* out, const float* in, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    unsigned u = __float_as_uint(in[i]);
    if ((u & 0x7fffffffu) > 0x7f800000u) { out[i] = (unsigned short)((u >> 16) | 0x40u); continue; }
    u += 0x7fffu + ((u >> 16) & 1u);
    out[i] = (unsigned short)(u >> 16);
  }
}
"#;

/// Host-side rounding identical to the device kernel, for tests.
pub fn bf16_round(x: f32) -> f32 {
    let u = x.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return f32::from_bits((u | 0x0040_0000) & 0xffff_0000);
    }
    let r = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    f32::from_bits(r & 0xffff_0000)
}

/// Format of a matrix product's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Fp32,
    Bf16,
}

/// One strided-batched product `C[m×n] = A[m×k]·B[k×n]`, `batch` times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Shape {
    pub name: &'static str,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Measurement {
    pub shape: Shape,
    pub format: Format,
    pub seconds_per_product: f64,
    pub tflops: f64,
    /// Relative L2 error of sampled output entries against FP64 products of
    /// the unrounded FP32 inputs.
    pub relative_l2_error_vs_f64: f64,
}

/// BF16 tensor-core GEMM with FP32 accumulation and FP32 output on row-major
/// operands, issued on one stream.
pub struct Bf16Gemm {
    blas: CudaBlas,
}

impl std::fmt::Debug for Bf16Gemm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bf16Gemm").finish_non_exhaustive()
    }
}

impl Bf16Gemm {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, GpuError> {
        Ok(Self { blas: CudaBlas::new(stream).map_err(err)? })
    }

    /// Row-major `C = alpha·A·B + beta·C`: `a` is m×k (bf16), `b` is k×n
    /// (bf16), `c` is m×n (f32); each with a batch stride in elements.
    ///
    /// # Safety
    /// The addresses must point to device buffers on the stream's context
    /// that hold `batch` matrices of the stated shapes at the given strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, (m, n, k): (usize, usize, usize), a: (u64, usize), b: (u64, usize), c: (u64, usize), batch: usize, alpha: f32, beta: f32) -> Result<(), GpuError> {
        let i = |v: usize| i32::try_from(v).map_err(|_| GpuError("GEMM dimension exceeds i32".into()));
        // Column-major view of row-major storage: C^T = B^T · A^T.
        // SAFETY: guaranteed by the caller; alpha and beta are host scalars.
        unsafe {
            blas::gemm_strided_batched_ex(
                *self.blas.handle(),
                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                i(n)?,
                i(m)?,
                i(k)?,
                (&raw const alpha).cast(),
                b.0 as *const _,
                blas_sys::cudaDataType::CUDA_R_16BF,
                i(n)?,
                b.1 as i64,
                a.0 as *const _,
                blas_sys::cudaDataType::CUDA_R_16BF,
                i(k)?,
                a.1 as i64,
                (&raw const beta).cast(),
                c.0 as *mut _,
                blas_sys::cudaDataType::CUDA_R_32F,
                i(n)?,
                c.1 as i64,
                i(batch)?,
                blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            )
        }
        .map_err(err)
    }
}

/// Products of the planned B1 base model (d 768, 12 heads, d_ff 3072,
/// vocabulary 32,768, context 1,024) for a micro-batch of 8 sequences.
pub const B1_SHAPES: [Shape; 6] = [
    Shape { name: "qkv_projection", m: 8192, n: 2304, k: 768, batch: 1 },
    Shape { name: "attention_output", m: 8192, n: 768, k: 768, batch: 1 },
    Shape { name: "mlp_up", m: 8192, n: 3072, k: 768, batch: 1 },
    Shape { name: "mlp_down", m: 8192, n: 768, k: 3072, batch: 1 },
    Shape { name: "attention_scores", m: 1024, n: 1024, k: 64, batch: 96 },
    Shape { name: "vocabulary_logits", m: 8192, n: 32768, k: 768, batch: 1 },
];

struct Device {
    stream: Arc<CudaStream>,
    sgemm: CudaBlas,
    bf16: Bf16Gemm,
    convert: CudaFunction,
}

fn ptr<T>(s: &CudaSlice<T>, stream: &Arc<CudaStream>) -> u64 {
    let (p, _guard) = s.device_ptr(stream);
    p
}

fn to_bf16(dev: &Device, src: &CudaSlice<f32>, len: usize) -> Result<CudaSlice<u16>, GpuError> {
    let out = dev.stream.alloc_zeros::<u16>(len).map_err(err)?;
    let (o, i) = (ptr(&out, &dev.stream), ptr(src, &dev.stream));
    let n = len as i64;
    let mut b = dev.stream.launch_builder(&dev.convert);
    b.arg(&o).arg(&i).arg(&n);
    let blocks = u32::try_from(len.div_ceil(256).min(65_535)).unwrap_or(65_535);
    // SAFETY: `out` and `src` hold `len` elements on this stream's context.
    unsafe { b.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(err)?;
    Ok(out)
}

fn rel_l2(got: &[f64], want: &[f64]) -> f64 {
    let diff: f64 = got.iter().zip(want).map(|(g, w)| (g - w).powi(2)).sum();
    let norm: f64 = want.iter().map(|w| w * w).sum();
    (diff / norm.max(1e-300)).sqrt()
}

/// Measures FP32 and BF16 products for every shape on device `ordinal`.
/// Operands are uniform in [-1, 1) from `seed`; each product runs `repeats`
/// timed times after two warm-up runs, and `samples` output entries of the
/// first batch matrix are checked against FP64 host products.
pub fn measure(ordinal: usize, shapes: &[Shape], repeats: usize, samples: usize, seed: u64) -> Result<Vec<Measurement>, GpuError> {
    libraries_present()?;
    let ctx = CudaContext::new(ordinal).map_err(err)?;
    let stream = ctx.default_stream();
    let (major, minor) = ctx.compute_capability().map_err(err)?;
    let ptx = compile_ptx_with_opts(CONVERT, CompileOptions { options: vec![format!("--gpu-architecture=compute_{major}{minor}")], ..Default::default() })
        .map_err(|e| GpuError(format!("kernel compilation failed: {e:?}")))?;
    let module = ctx.load_module(ptx).map_err(err)?;
    let dev = Device {
        stream: stream.clone(),
        sgemm: CudaBlas::new(stream.clone()).map_err(err)?,
        bf16: Bf16Gemm::new(stream.clone())?,
        convert: module.load_function("f32_to_bf16").map_err(err)?,
    };
    // SAFETY: valid handle owned by `dev.sgemm`; FP32 SGEMM without TF32.
    unsafe { blas_sys::cublasSetMathMode(*dev.sgemm.handle(), blas_sys::cublasMath_t::CUBLAS_DEFAULT_MATH) }.result().map_err(err)?;

    let mut out = Vec::new();
    for &shape in shapes {
        let Shape { m, n, k, batch, .. } = shape;
        let mut rng = Rng::stream(seed, shape.name);
        let mut fill = |len: usize| -> Vec<f32> { (0..len).map(|_| (2.0 * rng.f64() - 1.0) as f32).collect() };
        let (a_host, b_host) = (fill(batch * m * k), fill(batch * k * n));
        let a32 = stream.clone_htod(&a_host).map_err(err)?;
        let b32 = stream.clone_htod(&b_host).map_err(err)?;
        let a16 = to_bf16(&dev, &a32, a_host.len())?;
        let b16 = to_bf16(&dev, &b32, b_host.len())?;
        let c = stream.alloc_zeros::<f32>(batch * m * n).map_err(err)?;
        let (pa32, pb32, pa16, pb16, pc) = (ptr(&a32, &stream), ptr(&b32, &stream), ptr(&a16, &stream), ptr(&b16, &stream), ptr(&c, &stream));

        let mut pick = Rng::stream(seed, &format!("{}-samples", shape.name));
        let entries: Vec<(usize, usize)> = (0..samples).map(|_| (pick.index(m), pick.index(n))).collect();
        let want: Vec<f64> = entries.iter().map(|&(i, j)| (0..k).map(|p| f64::from(a_host[i * k + p]) * f64::from(b_host[p * n + j])).sum()).collect();

        for format in [Format::Fp32, Format::Bf16] {
            let run = || -> Result<(), GpuError> {
                match format {
                    Format::Fp32 => {
                        let (alpha, beta) = (1f32, 0f32);
                        let i = |v: usize| i32::try_from(v).map_err(|_| GpuError("GEMM dimension exceeds i32".into()));
                        // SAFETY: the buffers hold `batch` matrices of the
                        // stated shapes; alpha and beta are host scalars.
                        unsafe {
                            blas::sgemm_strided_batched(
                                *dev.sgemm.handle(),
                                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                                i(n)?,
                                i(m)?,
                                i(k)?,
                                &alpha,
                                pb32 as *const f32,
                                i(n)?,
                                (k * n) as i64,
                                pa32 as *const f32,
                                i(k)?,
                                (m * k) as i64,
                                &beta,
                                pc as *mut f32,
                                i(n)?,
                                (m * n) as i64,
                                i(batch)?,
                            )
                        }
                        .map_err(err)
                    }
                    // SAFETY: as above, for the bf16 copies of the operands.
                    Format::Bf16 => unsafe { dev.bf16.run((m, n, k), (pa16, m * k), (pb16, k * n), (pc, m * n), batch, 1.0, 0.0) },
                }
            };
            run()?;
            run()?;
            stream.synchronize().map_err(err)?;
            let started = Instant::now();
            for _ in 0..repeats {
                run()?;
            }
            stream.synchronize().map_err(err)?;
            let seconds = started.elapsed().as_secs_f64() / repeats as f64;
            let first: Vec<f32> = stream.clone_dtoh(&c.slice(0..m * n)).map_err(err)?;
            let got: Vec<f64> = entries.iter().map(|&(i, j)| f64::from(first[i * n + j])).collect();
            out.push(Measurement {
                shape,
                format,
                seconds_per_product: seconds,
                tflops: 2.0 * (m * n * k * batch) as f64 / seconds / 1e12,
                relative_l2_error_vs_f64: rel_l2(&got, &want),
            });
        }
    }
    Ok(out)
}
