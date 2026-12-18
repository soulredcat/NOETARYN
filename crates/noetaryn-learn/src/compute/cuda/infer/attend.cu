// SPDX-License-Identifier: Apache-2.0
// Exact causal attention of FP32 inference over the key-value cache. Row
// r = s * nq + i (position pos0[s] + i of sequence s) attends to positions
// 0..=pos0[s] + i of cache slot slot[s]. One block of 4 warps per (16
// queries, head, sequence); keys and values pass through shared memory 32
// positions at a time and each query keeps an online softmax. Compiled with
// -DHD=<head dimension> (at most 128) and -DHOLES=1 when row r also skips
// the keys holes[r].x .. holes[r].y - 1 (isolated trace steps; key 0 is never
// skipped). Header-free for NVRTC.

#define QT 16
#define KT 32
#define WARPS 4
#define RPW (QT / WARPS)
#define DPL ((HD + 31) / 32)
#define FULL 0xffffffffu
#define NEG_INF (-__int_as_float(0x7f800000))

extern "C" __global__ void __launch_bounds__(WARPS * 32) attend(float* y, const float* qkv, const float* kc, const float* vc, const unsigned* slot,
                                                                const unsigned* pos0, int nq, int ctx, int heads, const uint2* holes, float scale) {
  __shared__ float sq[QT][HD];
  __shared__ float sk[KT][HD + 1];
  __shared__ float sv[KT][HD];
  int q0 = blockIdx.x * QT, h = blockIdx.y, s = blockIdx.z, d = heads * HD;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int rows = min(QT, nq - q0), first = pos0[s] + q0, last = first + rows - 1;
  const float* kh = kc + ((size_t)slot[s] * heads + h) * ctx * HD;
  const float* vh = vc + ((size_t)slot[s] * heads + h) * ctx * HD;
  for (int e = threadIdx.x; e < QT * HD; e += WARPS * 32) {
    int r = e / HD, c = e % HD;
    sq[r][c] = r < rows ? qkv[(size_t)(s * nq + q0 + r) * 3 * d + h * HD + c] : 0.f;
  }
  float m[RPW], l[RPW], acc[RPW][DPL];
#pragma unroll
  for (int rr = 0; rr < RPW; rr++) {
    m[rr] = NEG_INF;
    l[rr] = 0.f;
#pragma unroll
    for (int k = 0; k < DPL; k++) acc[rr][k] = 0.f;
  }
  for (int k0 = 0; k0 <= last; k0 += KT) {
    __syncthreads();
    for (int e = threadIdx.x; e < KT * HD; e += WARPS * 32) {
      int r = e / HD, c = e % HD;
      bool live = k0 + r <= last;
      sk[r][c] = live ? kh[(size_t)(k0 + r) * HD + c] : 0.f;
      sv[r][c] = live ? vh[(size_t)(k0 + r) * HD + c] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < RPW; rr++) {
      int r = warp * RPW + rr, qp = first + r;
      if (r >= rows || k0 > qp) continue;
      int kp = k0 + lane;
      bool live = kp <= qp;
#if HOLES
      const uint2 hole = holes[(size_t)s * nq + q0 + r];
      live = live && !(kp >= (int)hole.x && kp < (int)hole.y);
#endif
      float sc = NEG_INF;
      if (live) {
        float a = 0.f;
#pragma unroll 16
        for (int c = 0; c < HD; c++) a = fmaf(sq[r][c], sk[lane][c], a);
        sc = a * scale;
      }
      float tm = sc;
      for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(FULL, tm, o));
      float mn = fmaxf(m[rr], tm), corr = expf(m[rr] - mn);
      float p = live ? expf(sc - mn) : 0.f, ps = p;
      for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(FULL, ps, o);
      l[rr] = l[rr] * corr + ps;
      m[rr] = mn;
#pragma unroll
      for (int k = 0; k < DPL; k++) acc[rr][k] *= corr;
      int nk = min(KT, qp - k0 + 1);
      for (int j = 0; j < nk; j++) {
        float pj = __shfl_sync(FULL, p, j);
#pragma unroll
        for (int k = 0; k < DPL; k++)
          if (lane + 32 * k < HD) acc[rr][k] = fmaf(pj, sv[j][lane + 32 * k], acc[rr][k]);
      }
    }
  }
#pragma unroll
  for (int rr = 0; rr < RPW; rr++) {
    int r = warp * RPW + rr;
    if (r >= rows) continue;
    float* out = y + (size_t)(s * nq + q0 + r) * d + h * HD;
#pragma unroll
    for (int k = 0; k < DPL; k++)
      if (lane + 32 * k < HD) out[lane + 32 * k] = acc[rr][k] / l[rr];
  }
}
