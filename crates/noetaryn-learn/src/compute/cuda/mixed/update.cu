// SPDX-License-Identifier: Apache-2.0
// Update kernels of the mixed-precision step: the global gradient norm and
// clipping factor computed on the device, the AdamW update of the FP32
// master weights, and their BF16 mirror. The step's learning rate and bias
// corrections are read from device memory, so a captured step replays with
// new values. Header-free for NVRTC (sm_80 or newer).

typedef unsigned short bf16;
#define GRID_STRIDE(i, n) for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

__device__ __forceinline__ bf16 to_bf16(float x) {
  bf16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ double block_sum_d(double v, double* sh) {
  int t = threadIdx.x; sh[t] = v; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
  double r = sh[0]; __syncthreads(); return r;
}

// part[c] = sum of squares of x over chunk c, in FP64.
extern "C" __global__ void sumsq_partial(double* part, const float* x, long long n, long long chunk) {
  __shared__ double sh[256];
  long long c = blockIdx.x, i0 = c * chunk, i1 = min(n, i0 + chunk);
  double a = 0.0; for (long long i = i0 + threadIdx.x; i < i1; i += blockDim.x) { double v = x[i]; a += v * v; }
  a = block_sum_d(a, sh); if (threadIdx.x == 0) part[c] = a;
}

// One block: norm = sqrt(sum of the partials), clip = max_norm / norm when
// the norm exceeds max_norm, else 1.
extern "C" __global__ void norm_clip(double* norm, float* clip, const double* part, int chunks, float max_norm) {
  __shared__ double sh[256];
  double a = 0.0; for (int c = threadIdx.x; c < chunks; c += blockDim.x) a += part[c];
  a = block_sum_d(a, sh);
  if (threadIdx.x == 0) {
    double n = sqrt(a);
    *norm = n;
    *clip = n > (double)max_norm ? (float)((double)max_norm / n) : 1.f;
  }
}

// The BF16 mirror index of master index i: the token embedding (the first
// `split` values) keeps its index; later values move by `shift` (the
// mirror's zero padding rows of the token embedding).
__device__ __forceinline__ long long mirror_at(long long i, long long split, long long shift) { return i < split ? i : i + shift; }

// AdamW on the FP32 master weights with decoupled weight decay where mask is
// 1; s = {learning rate, 1 - beta1^t, 1 - beta2^t}; also refreshes the mirror.
extern "C" __global__ void adamw(float* p, float* m, float* v, bf16* p16, const float* g, const unsigned char* mask, const float* s, const float* clip,
                                 long long n, long long split, long long shift, float b1, float b2, float eps, float wd) {
  const float lr = s[0], bc1 = s[1], bc2 = s[2], c = *clip;
  GRID_STRIDE(i, n) {
    float gi = g[i] * c;
    float mi = b1 * m[i] + (1.f - b1) * gi, vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    float pi = p[i] - lr * (upd + wd * (float)mask[i] * p[i]);
    p[i] = pi;
    p16[mirror_at(i, split, shift)] = to_bf16(pi);
  }
}

// Writes the BF16 mirror of the master weights.
extern "C" __global__ void mirror(bf16* p16, const float* p, long long n, long long split, long long shift) {
  GRID_STRIDE(i, n) p16[mirror_at(i, split, shift)] = to_bf16(p[i]);
}
