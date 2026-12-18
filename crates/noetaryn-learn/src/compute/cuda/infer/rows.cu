// SPDX-License-Identifier: Apache-2.0
// Row kernels of FP32 inference: embedding at each sequence's positions,
// LayerNorm, the key-value cache, row gathers, and the per-row likelihood
// and argmax of logits. Header-free for NVRTC.
//
// A pass holds `seqs` sequences of `nq` rows each: row r = s * nq + i is
// cache position pos0[s] + i of sequence s, whose keys and values live in
// cache slot slot[s] ([slot][head][ctx][head_dim]), and adds the embedding
// of position pos_ids[r] (model/steps.rs).

#define LN_EPS 1e-5f
#define NEG_INF (-__int_as_float(0x7f800000))
// -ln(1e-30): the CPU scorer floors probabilities at 1e-30.
#define NLL_CAP 69.07755278982137

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

extern "C" __global__ void embed(float* x, const float* tok, const float* pos, const unsigned* ids, const unsigned* pos_ids, int d) {
  int r = blockIdx.x;
  const float* e = tok + (size_t)ids[r] * d;
  const float* p = pos + (size_t)pos_ids[r] * d;
  for (int j = threadIdx.x; j < d; j += blockDim.x) x[(size_t)r * d + j] = e[j] + p[j];
}

// One warp per row; two passes over the row for the variance.
extern "C" __global__ void layernorm(float* y, const float* x, const float* g, const float* b, int d, int rows) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * d;
  float s = 0.f;
  for (int j = lane; j < d; j += 32) s += xr[j];
  float mu = warp_sum(s) / d, v = 0.f;
  for (int j = lane; j < d; j += 32) { float t = xr[j] - mu; v += t * t; }
  float rs = 1.0f / sqrtf(warp_sum(v) / d + LN_EPS);
  for (int j = lane; j < d; j += 32) y[(size_t)r * d + j] = (xr[j] - mu) * rs * g[j] + b[j];
}

// Keys and values of each row (columns d..3d of the fused projection) into the cache.
extern "C" __global__ void kv_store(float* kc, float* vc, const float* qkv, const unsigned* slot, const unsigned* pos0, int nq, int ctx, int heads, int hd) {
  int r = blockIdx.x, s = r / nq, d = heads * hd;
  size_t base = (size_t)slot[s] * heads * ctx * hd, p = pos0[s] + r % nq;
  const float* row = qkv + (size_t)r * 3 * d;
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    size_t at = base + ((size_t)(j / hd) * ctx + p) * hd + j % hd;
    kc[at] = row[d + j];
    vc[at] = row[2 * d + j];
  }
}

// dst row s = src row rows[s].
extern "C" __global__ void gather(float* dst, const float* src, const unsigned* rows, int d) {
  int s = blockIdx.x;
  for (int j = threadIdx.x; j < d; j += blockDim.x) dst[(size_t)s * d + j] = src[(size_t)rows[s] * d + j];
}

// Block reductions over 256 threads in a fixed order.
__device__ double block_sum(double v, double* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
  __syncthreads();
  double t = 0.0;
  for (int w = 0; w < blockDim.x / 32; w++) t += sh[w];
  __syncthreads();
  return t;
}

__device__ float block_max(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
  __syncthreads();
  float t = NEG_INF;
  for (int w = 0; w < blockDim.x / 32; w++) t = fmaxf(t, sh[w]);
  __syncthreads();
  return t;
}

// One block per row: -ln softmax(row)[target] in FP64, capped like the CPU
// scorer; 0 for a negative target (a position not scored).
extern "C" __global__ void nll(double* out, const float* logits, const int* targets, int vocab, int ld) {
  __shared__ float shm[32];
  __shared__ double shs[32];
  int r = blockIdx.x, t = targets[r];
  if (t < 0) {
    if (threadIdx.x == 0) out[r] = 0.0;
    return;
  }
  const float* row = logits + (size_t)r * ld;
  float m = NEG_INF;
  for (int j = threadIdx.x; j < vocab; j += blockDim.x) m = fmaxf(m, row[j]);
  m = block_max(m, shm);
  double s = 0.0;
  for (int j = threadIdx.x; j < vocab; j += blockDim.x) s += exp((double)(row[j] - m));
  s = block_sum(s, shs);
  if (threadIdx.x == 0) out[r] = fmin(log(s) - (double)(row[t] - m), NLL_CAP);
}

// One block per row: the first index of the largest logit (NaN never wins), as the CPU scorer.
extern "C" __global__ void argmax(unsigned* out, const float* logits, int vocab, int ld) {
  __shared__ float sv[256];
  __shared__ unsigned si[256];
  const float* row = logits + (size_t)blockIdx.x * ld;
  float best = NEG_INF;
  unsigned at = 0;
  for (int j = threadIdx.x; j < vocab; j += blockDim.x)
    if (row[j] > best) { best = row[j]; at = j; }
  sv[threadIdx.x] = best;
  si[threadIdx.x] = at;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      float v = sv[threadIdx.x + o];
      unsigned i = si[threadIdx.x + o];
      if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}
