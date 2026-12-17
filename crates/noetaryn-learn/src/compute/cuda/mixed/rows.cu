// SPDX-License-Identifier: Apache-2.0
// Row kernels of the mixed-precision step: embedding, LayerNorm forward and
// backward, LayerNorm parameter gradients, cross-entropy over a logits chunk
// and the embedding gradients. Header-free for NVRTC: BF16 values travel as
// 16-bit integers converted with inline PTX (sm_80 or newer). The residual
// stream, LayerNorm statistics and every gradient sum are FP32; LayerNorm
// outputs feed tensor-core products in BF16. Every reduction has a fixed
// shape, so results are bitwise reproducible.

typedef unsigned short bf16;
#define LN_EPS 1e-5f
#define NEG_INF __int_as_float(0xff800000)

struct __align__(16) f4 { float x, y, z, w; };
struct __align__(8) u2 { unsigned x, y; };

__device__ __forceinline__ unsigned pack(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Fixed-shape tree reductions over a power-of-two block.
__device__ __forceinline__ float block_sum(float v, float* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
  float r = sh[0]; __syncthreads(); return r;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]); __syncthreads(); }
  float r = sh[0]; __syncthreads(); return r;
}

// x[n] = tok[ids[n]] + pos[n % T]; one block per row.
extern "C" __global__ void embed(float* x, const float* tok, const float* pos, const unsigned* ids, int T, int d) {
  size_t n = blockIdx.x;
  for (int j = threadIdx.x; j < d; j += blockDim.x) x[n * d + j] = tok[(size_t)ids[n] * d + j] + pos[(n % T) * d + j];
}

// One warp per row (d a multiple of 4): y = (x - mean) * rstd * g + b in BF16;
// mean and rstd are kept for the backward pass.
extern "C" __global__ void ln_fwd(bf16* y, float* mean, float* rstd, const float* x, const float* g, const float* b, int d, int rows) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const f4* xr = (const f4*)(x + (size_t)row * d);
  const f4 *g4 = (const f4*)g, *b4 = (const f4*)b;
  float s = 0.f;
  for (int j = lane; j < d / 4; j += 32) { f4 v = xr[j]; s += (v.x + v.y) + (v.z + v.w); }
  const float mu = warp_sum(s) / d;
  float q = 0.f;
  for (int j = lane; j < d / 4; j += 32) {
    f4 v = xr[j];
    float a = v.x - mu, c = v.y - mu, e = v.z - mu, f = v.w - mu;
    q += (a * a + c * c) + (e * e + f * f);
  }
  const float r = 1.f / sqrtf(warp_sum(q) / d + LN_EPS);
  if (lane == 0) { mean[row] = mu; rstd[row] = r; }
  u2* yr = (u2*)(y + (size_t)row * d);
  for (int j = lane; j < d / 4; j += 32) {
    f4 v = xr[j], gg = g4[j], bb = b4[j];
    yr[j] = u2{pack((v.x - mu) * r * gg.x + bb.x, (v.y - mu) * r * gg.y + bb.y), pack((v.z - mu) * r * gg.z + bb.z, (v.w - mu) * r * gg.w + bb.w)};
  }
}

// One warp per row: dx = dres + rstd * (dy*g - mean(dy*g) - xhat * mean(dy*g*xhat)),
// written in FP32 and BF16; dres may be null and may alias dx.
extern "C" __global__ void ln_bwd(float* dx, bf16* dx16, const float* dres, const float* dy, const float* x, const float* g, const float* mean, const float* rstd, int d, int rows) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const size_t off = (size_t)row * d;
  const f4 *xr = (const f4*)(x + off), *dyr = (const f4*)(dy + off), *g4 = (const f4*)g;
  const float mu = mean[row], r = rstd[row];
  float a = 0.f, c = 0.f;
  for (int j = lane; j < d / 4; j += 32) {
    f4 v = xr[j], u = dyr[j], gg = g4[j];
    float h0 = u.x * gg.x, h1 = u.y * gg.y, h2 = u.z * gg.z, h3 = u.w * gg.w;
    a += (h0 + h1) + (h2 + h3);
    c += (h0 * (v.x - mu) + h1 * (v.y - mu)) * r + (h2 * (v.z - mu) + h3 * (v.w - mu)) * r;
  }
  a = warp_sum(a) / d;
  c = warp_sum(c) / d;
  const f4* rr = dres ? (const f4*)(dres + off) : nullptr;
  f4* out = (f4*)(dx + off);
  u2* out16 = (u2*)(dx16 + off);
  for (int j = lane; j < d / 4; j += 32) {
    f4 v = xr[j], u = dyr[j], gg = g4[j], base = rr ? rr[j] : f4{0.f, 0.f, 0.f, 0.f};
    f4 o;
    o.x = base.x + r * (u.x * gg.x - a - (v.x - mu) * r * c);
    o.y = base.y + r * (u.y * gg.y - a - (v.y - mu) * r * c);
    o.z = base.z + r * (u.z * gg.z - a - (v.z - mu) * r * c);
    o.w = base.w + r * (u.w * gg.w - a - (v.w - mu) * r * c);
    out[j] = o;
    out16[j] = u2{pack(o.x, o.y), pack(o.z, o.w)};
  }
}

// Per-chunk partial sums (rows in order) of the LayerNorm gain and bias gradients.
extern "C" __global__ void ln_param_partial(float* pg, float* pb, const float* dy, const float* x, const float* mean, const float* rstd, int N, int d, int rows) {
  int c = blockIdx.x; int r0 = c * rows; int r1 = min(N, r0 + rows);
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    float ag = 0.f, ab = 0.f;
    for (int r = r0; r < r1; r++) { float dv = dy[(size_t)r * d + j]; ag += dv * (x[(size_t)r * d + j] - mean[r]) * rstd[r]; ab += dv; }
    pg[(size_t)c * d + j] = ag; pb[(size_t)c * d + j] = ab;
  }
}

// out[j] += partial sums over chunks, in chunk order.
extern "C" __global__ void sum_chunks(float* out, const float* part, int chunks, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= n) return;
  float a = 0.f; for (int c = 0; c < chunks; c++) a += part[(size_t)c * n + j];
  out[j] += a;
}

// dst[j] += src[j].
extern "C" __global__ void add_into(float* dst, const float* src, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x; if (j < n) dst[j] += src[j];
}

// One block per row of a logits chunk [R, Vp] (V real columns): loss = lse -
// logit[target]; dlogits = (softmax - onehot) * scale in BF16, zero in the
// padding columns.
extern "C" __global__ void xent(bf16* dl, float* loss, const float* logits, const unsigned* targets, int V, int Vp, float scale) {
  __shared__ float sh[256];
  const size_t row = blockIdx.x;
  const float* l = logits + row * Vp;
  bf16* o = dl + row * Vp;
  const unsigned tgt = targets[row];
  float m = NEG_INF; for (int j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, l[j]);
  m = block_max(m, sh);
  float s = 0.f; for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(l[j] - m);
  const float lse = m + logf(block_sum(s, sh));
  if (threadIdx.x == 0) loss[row] = lse - l[tgt];
  for (int j = 2 * threadIdx.x; j < Vp; j += 2 * blockDim.x) {
    float p0 = j < V ? (expf(l[j] - lse) - (j == (int)tgt ? 1.f : 0.f)) * scale : 0.f;
    float p1 = j + 1 < V ? (expf(l[j + 1] - lse) - (j + 1 == (int)tgt ? 1.f : 0.f)) * scale : 0.f;
    *(unsigned*)(o + j) = pack(p0, p1);
  }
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
