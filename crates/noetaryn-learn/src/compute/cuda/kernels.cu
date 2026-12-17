// SPDX-License-Identifier: Apache-2.0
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
