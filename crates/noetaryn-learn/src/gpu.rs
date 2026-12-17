// SPDX-License-Identifier: Apache-2.0
//! CUDA training backend: the training path of `noetaryn-learn` (ADR-022).
//!
//! Implements the model of [`crate::model`] and the AdamW step for a whole
//! batch at once; [`crate::reference`] is the oracle it is verified against.
//! Dense products run through cuBLAS SGEMM in full FP32 (default math mode:
//! no TF32 or reduced-precision reductions); everything else is a small
//! kernel compiled for the device at start-up with NVRTC. All work is issued
//! on one stream and every reduction has a fixed order (no atomics), so a
//! run is bitwise reproducible on the same device, driver and library
//! versions. Results agree with the CPU reference to floating-point rounding
//! (checked by `noetaryn-learn gpu-check`), not bitwise.
//!
//! The CUDA driver, NVRTC and cuBLAS are loaded at run time; requirements
//! are in docs/ACCELERATION.md.

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::sync::Arc;

use cudarc::cublas::{result as blas, sys as blas_sys, CudaBlas};
use cudarc::driver::{result as drv, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use serde::{Deserialize, Serialize};

use crate::model::Layout;
use crate::train::{Stepper, TrainConfig, TrainState};

#[derive(Debug)]
pub struct GpuError(pub String);

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

impl From<GpuError> for io::Error {
    fn from(e: GpuError) -> Self {
        io::Error::other(e.0)
    }
}

fn err(e: impl fmt::Debug) -> GpuError {
    GpuError(format!("{e:?}"))
}

const KERNELS: &str = r#"
#define LN_EPS 1e-5f
#define GELU_C 0.7978846f
#define NEG_INF __int_as_float(0xff800000)
#define GRID_STRIDE(i, n) for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

// Fixed-shape tree reductions over a power-of-two block: deterministic.
__device__ __forceinline__ float block_sum(float v, float* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
  float r = sh[0]; __syncthreads(); return r;
}
__device__ __forceinline__ double block_sum_d(double v, double* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
  double r = sh[0]; __syncthreads(); return r;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]); __syncthreads(); }
  float r = sh[0]; __syncthreads(); return r;
}

extern "C" __global__ void embed(float* x, const float* tok, const float* pos, const unsigned* ids, int T, int d) {
  size_t n = blockIdx.x;
  for (int j = threadIdx.x; j < d; j += blockDim.x) x[n * d + j] = tok[(size_t)ids[n] * d + j] + pos[(n % T) * d + j];
}

extern "C" __global__ void layernorm_fwd(float* y, float* mean, float* rstd, const float* x, const float* g, const float* b, int d) {
  __shared__ float sh[256];
  size_t row = blockIdx.x; const float* xr = x + row * d; float* yr = y + row * d;
  float s = 0.f; for (int j = threadIdx.x; j < d; j += blockDim.x) s += xr[j];
  float mu = block_sum(s, sh) / d;
  float v = 0.f; for (int j = threadIdx.x; j < d; j += blockDim.x) { float c = xr[j] - mu; v += c * c; }
  float r = 1.0f / sqrtf(block_sum(v, sh) / d + LN_EPS);
  if (threadIdx.x == 0) { mean[row] = mu; rstd[row] = r; }
  for (int j = threadIdx.x; j < d; j += blockDim.x) yr[j] = (xr[j] - mu) * r * g[j] + b[j];
}

// dx += LayerNorm input gradient.
extern "C" __global__ void layernorm_bwd_dx(float* dx, const float* dy, const float* x, const float* g, const float* mean, const float* rstd, int d) {
  __shared__ float sh[256];
  size_t row = blockIdx.x; float mu = mean[row], r = rstd[row];
  const float* xr = x + row * d; const float* dyr = dy + row * d; float* dxr = dx + row * d;
  float a = 0.f, c = 0.f;
  for (int j = threadIdx.x; j < d; j += blockDim.x) { float xh = (xr[j] - mu) * r; float dh = dyr[j] * g[j]; a += dh; c += dh * xh; }
  a = block_sum(a, sh) / d; c = block_sum(c, sh) / d;
  for (int j = threadIdx.x; j < d; j += blockDim.x) { float xh = (xr[j] - mu) * r; dxr[j] += r * (dyr[j] * g[j] - a - xh * c); }
}

// Per-chunk partial sums (rows in order) of the gain and bias gradients.
extern "C" __global__ void ln_param_partial(float* pg, float* pb, const float* dy, const float* x, const float* mean, const float* rstd, int N, int d, int rows) {
  int c = blockIdx.x; int r0 = c * rows; int r1 = min(N, r0 + rows);
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    float ag = 0.f, ab = 0.f;
    for (int r = r0; r < r1; r++) { float dv = dy[(size_t)r * d + j]; ag += dv * (x[(size_t)r * d + j] - mean[r]) * rstd[r]; ab += dv; }
    pg[(size_t)c * d + j] = ag; pb[(size_t)c * d + j] = ab;
  }
}

extern "C" __global__ void colsum_partial(float* part, const float* y, int N, int n, int rows) {
  int c = blockIdx.x; int r0 = c * rows; int r1 = min(N, r0 + rows);
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    float a = 0.f; for (int r = r0; r < r1; r++) a += y[(size_t)r * n + j];
    part[(size_t)c * n + j] = a;
  }
}

// out[j] += partial sums over chunks, in chunk order.
extern "C" __global__ void sum_chunks(float* out, const float* part, int chunks, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= n) return;
  float a = 0.f; for (int c = 0; c < chunks; c++) a += part[(size_t)c * n + j];
  out[j] += a;
}

// y = (with_x ? x : 0) + bias broadcast over rows of width n.
extern "C" __global__ void bias_rows(float* y, const float* x, const float* b, long long count, int n, int with_x) {
  GRID_STRIDE(i, count) y[i] = (with_x ? x[i] : 0.f) + b[i % n];
}

__device__ __forceinline__ float gelu_t(float u) { return tanhf(GELU_C * (u + 0.044715f * u * u * u)); }
extern "C" __global__ void gelu_fwd(float* a, const float* u, long long count) {
  GRID_STRIDE(i, count) { float v = u[i]; a[i] = 0.5f * v * (1.f + gelu_t(v)); }
}
extern "C" __global__ void gelu_bwd(float* du, const float* u, long long count) {
  GRID_STRIDE(i, count) {
    float v = u[i]; float t = gelu_t(v);
    du[i] *= 0.5f * (1.f + t) + 0.5f * v * (1.f - t * t) * GELU_C * (1.f + 3.f * 0.044715f * v * v);
  }
}

// Columns [off, off + H*hd) of a [B*T, stride] matrix <-> head-major [B, H, T, hd].
extern "C" __global__ void split_cols(float* dst, const float* src, int stride, int off, int T, int H, int hd, long long count) {
  long long d = (long long)H * hd;
  GRID_STRIDE(i, count) {
    long long n = i / d; int c = i % d; int h = c / hd, e = c % hd; long long b = n / T; int t = n % T;
    dst[((b * H + h) * T + t) * hd + e] = src[n * stride + off + c];
  }
}
extern "C" __global__ void merge_cols(float* dst, const float* src, int stride, int off, int T, int H, int hd, long long count) {
  long long d = (long long)H * hd;
  GRID_STRIDE(i, count) {
    long long n = i / d; int c = i % d; int h = c / hd, e = c % hd; long long b = n / T; int t = n % T;
    dst[n * stride + off + c] = src[((b * H + h) * T + t) * hd + e];
  }
}

// One block per score row; positions after the query are zeroed.
extern "C" __global__ void causal_softmax(float* att, int T) {
  __shared__ float sh[256];
  size_t row = blockIdx.x; int t = row % T; float* a = att + row * T;
  float m = NEG_INF; for (int j = threadIdx.x; j <= t; j += blockDim.x) m = fmaxf(m, a[j]);
  m = block_max(m, sh);
  float s = 0.f; for (int j = threadIdx.x; j <= t; j += blockDim.x) { float e = expf(a[j] - m); a[j] = e; s += e; }
  float inv = 1.f / block_sum(s, sh);
  for (int j = threadIdx.x; j < T; j += blockDim.x) a[j] = j <= t ? a[j] * inv : 0.f;
}

// In place: d(att) -> d(scores) = att * (d(att) - sum(att * d(att))) * scale.
extern "C" __global__ void softmax_bwd(float* ds, const float* att, int T, float scale) {
  __shared__ float sh[256];
  size_t row = blockIdx.x; int t = row % T; const float* a = att + row * T; float* g = ds + row * T;
  float s = 0.f; for (int j = threadIdx.x; j <= t; j += blockDim.x) s += a[j] * g[j];
  s = block_sum(s, sh);
  for (int j = threadIdx.x; j < T; j += blockDim.x) g[j] = j <= t ? a[j] * (g[j] - s) * scale : 0.f;
}

// In place: logits -> (softmax - onehot) * scale; per-row NLL in nats.
extern "C" __global__ void xent(float* logits, float* loss, const unsigned* targets, int V, float scale) {
  __shared__ float sh[256];
  size_t row = blockIdx.x; float* l = logits + row * V; unsigned tgt = targets[row];
  float m = NEG_INF; for (int j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, l[j]);
  m = block_max(m, sh);
  float s = 0.f; for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(l[j] - m);
  float lse = m + logf(block_sum(s, sh));
  if (threadIdx.x == 0) loss[row] = lse - l[tgt];
  __syncthreads();
  for (int j = threadIdx.x; j < V; j += blockDim.x) l[j] = (expf(l[j] - lse) - (j == (int)tgt ? 1.f : 0.f)) * scale;
}

// Token-embedding gradient: one block per vocabulary entry sums the rows of
// its occurrences (host-built index, ascending positions): O(N*d), ordered.
extern "C" __global__ void embed_bwd_tok(float* gtok, const float* dx, const unsigned* start, const unsigned* order, int d) {
  unsigned v = blockIdx.x; unsigned s = start[v], e = start[v + 1];
  if (s == e) return;
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    float a = 0.f; for (unsigned i = s; i < e; i++) a += dx[(size_t)order[i] * d + j];
    gtok[(size_t)v * d + j] += a;
  }
}
extern "C" __global__ void embed_bwd_pos(float* gpos, const float* dx, int B, int T, int d) {
  int t = blockIdx.x;
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    float a = 0.f; for (int b = 0; b < B; b++) a += dx[((size_t)b * T + t) * d + j];
    gpos[(size_t)t * d + j] += a;
  }
}

extern "C" __global__ void sumsq_partial(double* part, const float* x, long long n, long long chunk) {
  __shared__ double sh[256];
  long long c = blockIdx.x, i0 = c * chunk, i1 = min(n, i0 + chunk);
  double a = 0.0; for (long long i = i0 + threadIdx.x; i < i1; i += blockDim.x) { double v = x[i]; a += v * v; }
  a = block_sum_d(a, sh); if (threadIdx.x == 0) part[c] = a;
}

extern "C" __global__ void adamw(float* p, float* m, float* v, const float* g, const float* mask, long long n,
                                 float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float clip) {
  GRID_STRIDE(i, n) {
    float gi = g[i] * clip;
    float mi = b1 * m[i] + (1.f - b1) * gi; float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    p[i] -= lr * (upd + wd * mask[i] * p[i]);
  }
}
"#;

const KERNEL_NAMES: [&str; 18] = [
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
const BLOCK: u32 = 256;
/// Rows per partial sum in column reductions (bias and LayerNorm gradients).
const ROWS_PER_CHUNK: usize = 64;
/// Elements per partial sum of the gradient norm.
const NORM_CHUNK: usize = 1 << 16;

/// True when the CUDA driver, NVRTC and cuBLAS libraries can be loaded.
pub fn libraries_present() -> Result<(), GpuError> {
    // SAFETY: each call only tries to load the library and reports success.
    let found = unsafe {
        [
            ("CUDA driver", cudarc::driver::sys::is_culib_present()),
            ("NVRTC", cudarc::nvrtc::sys::is_culib_present()),
            ("cuBLAS", cudarc::cublas::sys::is_culib_present()),
        ]
    };
    let missing: Vec<&str> = found.iter().filter(|(_, ok)| !ok).map(|(n, _)| *n).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(GpuError(format!(
            "CUDA libraries not found: {} (install the CUDA 13.1 NVRTC and cuBLAS packages; see docs/ACCELERATION.md)",
            missing.join(", ")
        )))
    }
}

fn grid(count: usize) -> LaunchConfig {
    let blocks = count.div_ceil(BLOCK as usize).clamp(1, 65_535) as u32;
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

fn per_row(rows: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

/// Kernel argument (pointers are raw device addresses).
#[derive(Clone, Copy)]
enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

fn int(v: usize) -> A {
    A::I(i32::try_from(v).expect("dimension exceeds i32"))
}

fn long(v: usize) -> A {
    A::L(v as i64)
}

/// A device allocation and its address. Kept alive by the engine; all work
/// runs on the engine's single stream, so no per-use synchronization.
struct Buf<T> {
    _slice: CudaSlice<T>,
    ptr: u64,
}

impl<T> Buf<T> {
    fn new(slice: CudaSlice<T>, stream: &Arc<CudaStream>) -> Self {
        let ptr = {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        };
        Self { _slice: slice, ptr }
    }
}

impl Buf<f32> {
    fn at(&self, offset: usize) -> u64 {
        self.ptr + 4 * offset as u64
    }
}

/// Saved activations (all layers) and per-step scratch.
struct Acts {
    x: Buf<f32>,
    ln1: Buf<f32>,
    mean1: Buf<f32>,
    rstd1: Buf<f32>,
    q: Buf<f32>,
    k: Buf<f32>,
    v: Buf<f32>,
    att: Buf<f32>,
    y: Buf<f32>,
    xmid: Buf<f32>,
    ln2: Buf<f32>,
    mean2: Buf<f32>,
    rstd2: Buf<f32>,
    fcpre: Buf<f32>,
    fcact: Buf<f32>,
    lnf: Buf<f32>,
    meanf: Buf<f32>,
    rstdf: Buf<f32>,
    qkv: Buf<f32>,
    yh: Buf<f32>,
    logits: Buf<f32>,
    losses: Buf<f32>,
    dx: Buf<f32>,
    dxmid: Buf<f32>,
    dln: Buf<f32>,
    dy: Buf<f32>,
    dyh: Buf<f32>,
    dqh: Buf<f32>,
    dkh: Buf<f32>,
    dvh: Buf<f32>,
    datt: Buf<f32>,
    dfc: Buf<f32>,
    dqkv: Buf<f32>,
    part: Buf<f32>,
    part2: Buf<f32>,
    norm_part: Buf<f64>,
    ids: Buf<u32>,
    targets: Buf<u32>,
    tok_start: Buf<u32>,
    tok_order: Buf<u32>,
}

/// Device memory held by the engine and the device totals at creation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeviceMemory {
    pub engine_bytes: u64,
    pub device_free_bytes: u64,
    pub device_total_bytes: u64,
}

/// Parameters, gradient, AdamW moments and activations for a fixed batch
/// resident on one CUDA device.
pub struct GpuEngine {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    kernels: HashMap<&'static str, CudaFunction>,
    layout: Layout,
    batch: usize,
    p: Buf<f32>,
    g: Buf<f32>,
    m: Buf<f32>,
    v: Buf<f32>,
    mask: Buf<f32>,
    a: Acts,
    engine_bytes: u64,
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

    fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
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
    fn gemm(&self, ta: bool, tb: bool, (m, n, k): (usize, usize, usize), a: (u64, usize, usize), b: (u64, usize, usize), c: (u64, usize, usize), batch: usize, alpha: f32, beta: f32) -> Result<(), GpuError> {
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
    fn colsum_into(&self, out: u64, y: u64, rows: usize, n: usize) -> Result<(), GpuError> {
        let chunks = rows.div_ceil(ROWS_PER_CHUNK);
        let part = self.a.part.at(0);
        self.launch("colsum_partial", per_row(chunks), &[A::P(part), A::P(y), int(rows), int(n), int(ROWS_PER_CHUNK)])?;
        self.launch("sum_chunks", grid(n), &[A::P(out), A::P(part), int(chunks), int(n)])
    }

    /// `dx += ∂/∂x` and gain/bias gradients for a LayerNorm whose gain is at
    /// parameter offset `gain` (bias directly after it).
    #[allow(clippy::too_many_arguments)]
    fn layernorm_backward(&self, dx: u64, dy: u64, x: u64, gain: usize, mean: u64, rstd: u64, rows: usize) -> Result<(), GpuError> {
        let d = self.layout.config.d_model;
        self.launch("layernorm_bwd_dx", per_row(rows), &[A::P(dx), A::P(dy), A::P(x), A::P(self.p.at(gain)), A::P(mean), A::P(rstd), int(d)])?;
        let chunks = rows.div_ceil(ROWS_PER_CHUNK);
        let (pg, pb) = (self.a.part.at(0), self.a.part2.at(0));
        self.launch("ln_param_partial", per_row(chunks), &[A::P(pg), A::P(pb), A::P(dy), A::P(x), A::P(mean), A::P(rstd), int(rows), int(d), int(ROWS_PER_CHUNK)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.g.at(gain)), A::P(pg), int(chunks), int(d)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.g.at(gain + d)), A::P(pb), int(chunks), int(d)])
    }

    fn upload_u32(&self, buf: &Buf<u32>, host: &[u32]) -> Result<(), GpuError> {
        // SAFETY: `buf` holds at least `host.len()` elements. The copy is
        // queued on our stream and `host` stays alive until the stream is
        // synchronized at the end of `gradients`.
        unsafe { drv::memcpy_htod_async(buf.ptr, host, self.stream.cu_stream()) }.map_err(err)
    }

    fn zero(&self, ptr: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: `ptr..ptr + 4·len` lies inside a live engine buffer.
        unsafe { drv::memset_d8_async(ptr, 0, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    fn copy(&self, dst: u64, src: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: both ranges lie inside distinct live engine buffers.
        unsafe { drv::memcpy_dtod_async(dst, src, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    fn download<T>(&self, src: u64, out: &mut [T]) -> Result<(), GpuError> {
        // SAFETY: `src` addresses at least `out.len()` elements of `T`; the
        // stream is synchronized before `out` is read.
        unsafe { drv::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }.map_err(err)?;
        self.stream.synchronize().map_err(err)
    }

    /// Forward and backward over `windows` (`batch` windows of `ctx + 1`
    /// tokens). Leaves the gradient of `loss_scale · Σ NLL` in the device
    /// gradient buffer; returns the summed NLL in nats.
    pub fn gradients(&mut self, windows: &[u32], loss_scale: f32) -> Result<f64, GpuError> {
        let c = self.layout.config;
        let (bsz, t, d, h, ff, vocab) = (self.batch, c.ctx, c.d_model, c.n_head, c.d_ff, c.vocab);
        let hd = d / h;
        let n = bsz * t;
        if windows.len() != bsz * (t + 1) {
            return Err(GpuError(format!("expected {} window tokens, got {}", bsz * (t + 1), windows.len())));
        }
        // Inputs, targets and the token -> positions index (counting sort).
        let mut ids = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        for w in windows.chunks(t + 1) {
            ids.extend_from_slice(&w[..t]);
            targets.extend_from_slice(&w[1..]);
        }
        if let Some(bad) = windows.iter().find(|&&id| id as usize >= vocab) {
            return Err(GpuError(format!("token {bad} outside the vocabulary")));
        }
        let mut start = vec![0u32; vocab + 1];
        for &id in &ids {
            start[id as usize + 1] += 1;
        }
        for i in 0..vocab {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut order = vec![0u32; n];
        for (pos, &id) in ids.iter().enumerate() {
            order[fill[id as usize] as usize] = pos as u32;
            fill[id as usize] += 1;
        }
        let a = &self.a;
        self.upload_u32(&a.ids, &ids)?;
        self.upload_u32(&a.targets, &targets)?;
        self.upload_u32(&a.tok_start, &start)?;
        self.upload_u32(&a.tok_order, &order)?;

        let lay = &self.layout;
        let (nd, nff) = (n * d, n * ff);
        let bh = bsz * h;
        let (att_sz, head_sz) = (t * t, t * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let p = |off: usize| self.p.at(off);
        let g = |off: usize| self.g.at(off);
        let (tok, pos, lnf_g) = (lay.tok(), lay.pos(), lay.lnf_g());
        let split = |dst: u64, src: u64, stride: usize, off: usize| {
            self.launch("split_cols", grid(nd), &[A::P(dst), A::P(src), int(stride), int(off), int(t), int(h), int(hd), long(nd)])
        };
        let merge = |dst: u64, src: u64, stride: usize, off: usize| {
            self.launch("merge_cols", grid(nd), &[A::P(dst), A::P(src), int(stride), int(off), int(t), int(h), int(hd), long(nd)])
        };
        let bias = |y: u64, x: u64, b: usize, count: usize, width: usize, with_x: bool| {
            self.launch("bias_rows", grid(count), &[A::P(y), A::P(x), A::P(p(b)), long(count), int(width), A::I(i32::from(with_x))])
        };
        let layernorm = |y: u64, mean: u64, rstd: u64, x: u64, gain: usize| {
            self.launch("layernorm_fwd", per_row(n), &[A::P(y), A::P(mean), A::P(rstd), A::P(x), A::P(p(gain)), A::P(p(gain + d)), int(d)])
        };

        self.zero(self.g.at(0), lay.total)?;
        self.launch("embed", per_row(n), &[A::P(a.x.at(0)), A::P(p(tok)), A::P(p(pos)), A::P(a.ids.ptr), int(t), int(d)])?;
        for (li, o) in lay.layers().iter().enumerate() {
            let x = a.x.at(li * nd);
            let ln1 = a.ln1.at(li * nd);
            layernorm(ln1, a.mean1.at(li * n), a.rstd1.at(li * n), x, o.ln1_g)?;
            let qkv = a.qkv.at(0);
            bias(qkv, qkv, o.b_qkv, 3 * nd, 3 * d, false)?;
            self.gemm(false, false, (n, 3 * d, d), (ln1, d, 0), (p(o.w_qkv), 3 * d, 0), (qkv, 3 * d, 0), 1, 1.0, 1.0)?;
            let (q, k, v) = (a.q.at(li * nd), a.k.at(li * nd), a.v.at(li * nd));
            split(q, qkv, 3 * d, 0)?;
            split(k, qkv, 3 * d, d)?;
            split(v, qkv, 3 * d, 2 * d)?;
            let att = a.att.at(li * bh * att_sz);
            self.gemm(false, true, (t, t, hd), (q, hd, head_sz), (k, hd, head_sz), (att, t, att_sz), bh, scale, 0.0)?;
            self.launch("causal_softmax", per_row(bh * t), &[A::P(att), int(t)])?;
            let yh = a.yh.at(0);
            self.gemm(false, false, (t, hd, t), (att, t, att_sz), (v, hd, head_sz), (yh, hd, head_sz), bh, 1.0, 0.0)?;
            let y = a.y.at(li * nd);
            merge(y, yh, d, 0)?;
            let xmid = a.xmid.at(li * nd);
            bias(xmid, x, o.b_o, nd, d, true)?;
            self.gemm(false, false, (n, d, d), (y, d, 0), (p(o.w_o), d, 0), (xmid, d, 0), 1, 1.0, 1.0)?;
            let ln2 = a.ln2.at(li * nd);
            layernorm(ln2, a.mean2.at(li * n), a.rstd2.at(li * n), xmid, o.ln2_g)?;
            let fcpre = a.fcpre.at(li * nff);
            bias(fcpre, fcpre, o.b_fc, nff, ff, false)?;
            self.gemm(false, false, (n, ff, d), (ln2, d, 0), (p(o.w_fc), ff, 0), (fcpre, ff, 0), 1, 1.0, 1.0)?;
            let fcact = a.fcact.at(li * nff);
            self.launch("gelu_fwd", grid(nff), &[A::P(fcact), A::P(fcpre), long(nff)])?;
            let xout = a.x.at((li + 1) * nd);
            bias(xout, xmid, o.b_proj, nd, d, true)?;
            self.gemm(false, false, (n, d, ff), (fcact, ff, 0), (p(o.w_proj), d, 0), (xout, d, 0), 1, 1.0, 1.0)?;
        }
        let xl = a.x.at(c.n_layer * nd);
        let (lnf, meanf, rstdf) = (a.lnf.at(0), a.meanf.at(0), a.rstdf.at(0));
        layernorm(lnf, meanf, rstdf, xl, lnf_g)?;
        let logits = a.logits.at(0);
        self.gemm(false, true, (n, vocab, d), (lnf, d, 0), (p(tok), d, 0), (logits, vocab, 0), 1, 1.0, 0.0)?;
        self.launch("xent", per_row(n), &[A::P(logits), A::P(a.losses.at(0)), A::P(a.targets.ptr), int(vocab), A::F(loss_scale)])?;

        // Backward. `logits` now holds d(logits).
        let (dx, dxmid, dln) = (a.dx.at(0), a.dxmid.at(0), a.dln.at(0));
        self.gemm(false, false, (n, d, vocab), (logits, vocab, 0), (p(tok), d, 0), (dln, d, 0), 1, 1.0, 0.0)?;
        self.gemm(true, false, (vocab, d, n), (logits, vocab, 0), (lnf, d, 0), (g(tok), d, 0), 1, 1.0, 1.0)?;
        self.zero(dx, nd)?;
        self.layernorm_backward(dx, dln, xl, lnf_g, meanf, rstdf, n)?;
        for (li, o) in lay.layers().iter().enumerate().rev() {
            // dx = ∂L/∂(block output); through the residual it also reaches xmid.
            let (x, xmid) = (a.x.at(li * nd), a.xmid.at(li * nd));
            let (ln1, ln2) = (a.ln1.at(li * nd), a.ln2.at(li * nd));
            let (fcpre, fcact) = (a.fcpre.at(li * nff), a.fcact.at(li * nff));
            self.copy(dxmid, dx, nd)?;
            self.colsum_into(g(o.b_proj), dx, n, d)?;
            self.gemm(true, false, (ff, d, n), (fcact, ff, 0), (dx, d, 0), (g(o.w_proj), d, 0), 1, 1.0, 1.0)?;
            let dfc = a.dfc.at(0);
            self.gemm(false, true, (n, ff, d), (dx, d, 0), (p(o.w_proj), d, 0), (dfc, ff, 0), 1, 1.0, 0.0)?;
            self.launch("gelu_bwd", grid(nff), &[A::P(dfc), A::P(fcpre), long(nff)])?;
            self.colsum_into(g(o.b_fc), dfc, n, ff)?;
            self.gemm(true, false, (d, ff, n), (ln2, d, 0), (dfc, ff, 0), (g(o.w_fc), ff, 0), 1, 1.0, 1.0)?;
            self.gemm(false, true, (n, d, ff), (dfc, ff, 0), (p(o.w_fc), ff, 0), (dln, d, 0), 1, 1.0, 0.0)?;
            self.layernorm_backward(dxmid, dln, xmid, o.ln2_g, a.mean2.at(li * n), a.rstd2.at(li * n), n)?;

            // Attention sub-block; dx becomes ∂L/∂(block input).
            self.copy(dx, dxmid, nd)?;
            self.colsum_into(g(o.b_o), dxmid, n, d)?;
            let y = a.y.at(li * nd);
            self.gemm(true, false, (d, d, n), (y, d, 0), (dxmid, d, 0), (g(o.w_o), d, 0), 1, 1.0, 1.0)?;
            let dy = a.dy.at(0);
            self.gemm(false, true, (n, d, d), (dxmid, d, 0), (p(o.w_o), d, 0), (dy, d, 0), 1, 1.0, 0.0)?;
            let dyh = a.dyh.at(0);
            split(dyh, dy, d, 0)?;
            let (q, k, v) = (a.q.at(li * nd), a.k.at(li * nd), a.v.at(li * nd));
            let att = a.att.at(li * bh * att_sz);
            let datt = a.datt.at(0);
            let (dqh, dkh, dvh) = (a.dqh.at(0), a.dkh.at(0), a.dvh.at(0));
            self.gemm(false, true, (t, t, hd), (dyh, hd, head_sz), (v, hd, head_sz), (datt, t, att_sz), bh, 1.0, 0.0)?;
            self.gemm(true, false, (t, hd, t), (att, t, att_sz), (dyh, hd, head_sz), (dvh, hd, head_sz), bh, 1.0, 0.0)?;
            self.launch("softmax_bwd", per_row(bh * t), &[A::P(datt), A::P(att), int(t), A::F(scale)])?;
            self.gemm(false, false, (t, hd, t), (datt, t, att_sz), (k, hd, head_sz), (dqh, hd, head_sz), bh, 1.0, 0.0)?;
            self.gemm(true, false, (t, hd, t), (datt, t, att_sz), (q, hd, head_sz), (dkh, hd, head_sz), bh, 1.0, 0.0)?;
            let dqkv = a.dqkv.at(0);
            merge(dqkv, dqh, 3 * d, 0)?;
            merge(dqkv, dkh, 3 * d, d)?;
            merge(dqkv, dvh, 3 * d, 2 * d)?;
            self.colsum_into(g(o.b_qkv), dqkv, n, 3 * d)?;
            self.gemm(true, false, (d, 3 * d, n), (ln1, d, 0), (dqkv, 3 * d, 0), (g(o.w_qkv), 3 * d, 0), 1, 1.0, 1.0)?;
            self.gemm(false, true, (n, d, 3 * d), (dqkv, 3 * d, 0), (p(o.w_qkv), 3 * d, 0), (dln, d, 0), 1, 1.0, 0.0)?;
            self.layernorm_backward(dx, dln, x, o.ln1_g, a.mean1.at(li * n), a.rstd1.at(li * n), n)?;
        }
        self.launch("embed_bwd_tok", per_row(vocab), &[A::P(g(tok)), A::P(dx), A::P(a.tok_start.ptr), A::P(a.tok_order.ptr), int(d)])?;
        self.launch("embed_bwd_pos", per_row(t), &[A::P(g(pos)), A::P(dx), int(bsz), int(t), int(d)])?;

        let mut losses = vec![0f32; n];
        self.download(a.losses.at(0), &mut losses)?;
        Ok(losses.iter().map(|&x| f64::from(x)).sum())
    }

    /// Global gradient norm (fixed-order, accumulated in f64), clipping and
    /// one AdamW update at `lr` with bias correction for `step` (0-based).
    pub fn adamw(&mut self, cfg: &TrainConfig, step: u64, lr: f32) -> Result<f64, GpuError> {
        let total = self.layout.total;
        let chunks = total.div_ceil(NORM_CHUNK);
        self.launch("sumsq_partial", per_row(chunks), &[A::P(self.a.norm_part.ptr), A::P(self.g.at(0)), long(total), long(NORM_CHUNK)])?;
        let mut partial = vec![0f64; chunks];
        self.download(self.a.norm_part.ptr, &mut partial)?;
        let grad_norm = partial.iter().sum::<f64>().sqrt();
        let clip = if grad_norm > f64::from(cfg.grad_clip) { (f64::from(cfg.grad_clip) / grad_norm) as f32 } else { 1.0 };
        let tt = (step + 1) as i32;
        let (bc1, bc2) = (1.0 - cfg.beta1.powi(tt), 1.0 - cfg.beta2.powi(tt));
        let args = [
            A::P(self.p.at(0)),
            A::P(self.m.at(0)),
            A::P(self.v.at(0)),
            A::P(self.g.at(0)),
            A::P(self.mask.at(0)),
            long(total),
            A::F(lr),
            A::F(cfg.beta1),
            A::F(cfg.beta2),
            A::F(cfg.eps),
            A::F(cfg.weight_decay),
            A::F(bc1),
            A::F(bc2),
            A::F(clip),
        ];
        self.launch("adamw", grid(total), &args)?;
        Ok(grad_norm)
    }

    pub fn gradient_host(&self) -> Result<Vec<f32>, GpuError> {
        let mut out = vec![0f32; self.layout.total];
        self.download(self.g.at(0), &mut out)?;
        Ok(out)
    }

    /// Copies parameters and AdamW moments into `state`.
    pub fn download_state(&self, state: &mut TrainState) -> Result<(), GpuError> {
        self.download(self.p.at(0), &mut state.params)?;
        self.download(self.m.at(0), &mut state.m)?;
        self.download(self.v.at(0), &mut state.v)
    }
}

/// [`Stepper`] over a [`GpuEngine`] sized for the configured batch.
#[derive(Debug)]
pub struct GpuStepper<'a> {
    cfg: &'a TrainConfig,
    engine: GpuEngine,
    ordinal: usize,
}

impl<'a> GpuStepper<'a> {
    pub fn new(cfg: &'a TrainConfig, layout: &Layout, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        Ok(Self { cfg, engine: GpuEngine::new(layout, cfg.batch_sequences, state, ordinal)?, ordinal })
    }

    pub fn engine(&self) -> &GpuEngine {
        &self.engine
    }
}

impl Stepper for GpuStepper<'_> {
    fn step(&mut self, windows: &[u32], state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        let loss_scale = 1.0 / (self.cfg.batch_sequences * self.cfg.model.ctx) as f32;
        let nll = self.engine.gradients(windows, loss_scale)?;
        let grad_norm = self.engine.adamw(self.cfg, state.step, lr)?;
        Ok((nll, grad_norm))
    }

    fn sync(&mut self, state: &mut TrainState) -> io::Result<()> {
        Ok(self.engine.download_state(state)?)
    }

    fn backend(&self) -> String {
        format!("cuda:{}", self.ordinal)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::model::ModelConfig;
    use crate::reference;
    use crate::rng::Rng;
    use crate::tokenizer::encode_document;
    use crate::train::{load_checkpoint, train, Event, TokenStream};

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
        let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
        (diff / norm.max(1e-300)).sqrt()
    }

    /// The tests need a CUDA device; without one they report and pass.
    fn engine_or_skip(layout: &Layout, batch: usize, state: &TrainState) -> Option<GpuEngine> {
        match GpuEngine::new(layout, batch, state, 0) {
            Ok(e) => Some(e),
            Err(e) => {
                eprintln!("skipping CUDA test: {e}");
                None
            }
        }
    }

    #[test]
    fn gradients_match_reference_and_are_deterministic() {
        let cfg = ModelConfig { vocab: 257, ctx: 16, d_model: 32, n_layer: 2, n_head: 2, d_ff: 64 };
        let layout = Layout::new(cfg);
        let state = TrainState::fresh(&layout, 7);
        let batch = 4;
        let Some(mut engine) = engine_or_skip(&layout, batch, &state) else { return };
        let mut rng = Rng::new(11);
        let windows: Vec<u32> = (0..batch * (cfg.ctx + 1)).map(|_| rng.below(256) as u32).collect();
        let scale = 1.0 / (batch * cfg.ctx) as f32;
        let (cpu_nll, cpu_grad) = reference::batch_gradient(&layout, &state.params, &windows, scale);

        let gpu_nll = engine.gradients(&windows, scale).unwrap();
        let gpu_grad = engine.gradient_host().unwrap();
        assert!((gpu_nll - cpu_nll).abs() / cpu_nll < 1e-5, "nll {gpu_nll} vs {cpu_nll}");
        assert!(rel_l2(&gpu_grad, &cpu_grad) < 1e-4, "gradient relative error {}", rel_l2(&gpu_grad, &cpu_grad));
        for t in &layout.tensors {
            let r = t.offset..t.offset + t.len();
            assert!(rel_l2(&gpu_grad[r.clone()], &cpu_grad[r]) < 1e-3, "tensor {}", t.name);
        }
        engine.gradients(&windows, scale).unwrap();
        assert_eq!(engine.gradient_host().unwrap(), gpu_grad, "repeated gradients differ");
    }

    #[test]
    fn training_learns_and_resumes_bitwise() {
        let model = ModelConfig { vocab: 257, ctx: 16, d_model: 16, n_layer: 2, n_head: 2, d_ff: 32 };
        let cfg = TrainConfig {
            model,
            seed: 5,
            steps: 40,
            batch_sequences: 8,
            lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 5,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            log_every: 1,
            eval_every: 0,
            checkpoint_every: 0,
        };
        let layout = Layout::new(model);
        let docs: Vec<Vec<u32>> = (0..200).map(|i| encode_document(&format!("the cat {} sleeps. the dogs sleep.", i % 7))).collect();
        let stream = TokenStream::pack(docs, 5);
        let valid = vec!["the cat 3 sleeps.".to_owned()];
        let run = |state: &mut TrainState, stop_at: u64, ckpt: Option<&std::path::Path>| {
            let mut stepper = GpuStepper::new(&cfg, &layout, state, 0).unwrap();
            let mut first = None;
            let summary = train(&cfg, &layout, &stream, &valid, state, &mut stepper, 2, stop_at, ckpt, |e| {
                if let Event::Step(s) = e {
                    first.get_or_insert(s.loss);
                }
                Ok(())
            })
            .unwrap();
            (summary, first)
        };
        let fresh = TrainState::fresh(&layout, cfg.seed);
        if engine_or_skip(&layout, cfg.batch_sequences, &fresh).is_none() {
            return;
        }
        let mut full = fresh.clone();
        let (summary, first) = run(&mut full, u64::MAX, None);
        assert!(summary.final_train_loss < first.unwrap() * 0.75, "{} vs {:?}", summary.final_train_loss, first);
        assert_eq!(summary.backend, "cuda:0");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ckpt.safetensors");
        let mut part = fresh;
        run(&mut part, 17, Some(&path));
        let mut loaded = load_checkpoint(&fs::read(&path).unwrap()).unwrap();
        assert_eq!((loaded.state.step, &loaded.state.params, loaded.config), (17, &part.params, cfg));
        run(&mut loaded.state, u64::MAX, None);
        assert_eq!(loaded.state.params, full.params, "resume is bitwise identical");
    }
}
