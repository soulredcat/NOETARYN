// SPDX-License-Identifier: Apache-2.0
// Causal attention, forward: exact softmax(Q K^T / sqrt(HD)) V computed tile
// by tile in shared memory and registers, never materializing the scores.
//
// qkv is [B*T, 3D] row-major (queries, keys, values; head h at columns
// h*HD of each part), y is [B*T, D], lse is [B, H, T]: per query row the
// base-2 log of its softmax denominator in units of c = log2(e) / sqrt(HD),
// which is all the backward pass needs to rebuild the probabilities.
//
// One block per (query tile of 16 * FWD_WARPS rows, head, sequence),
// launched longest first; each warp owns 16 query rows, holds their queries
// as A fragments, and keeps an online softmax (running maximum m, running
// sum l) across key tiles. Key and value tiles are double-buffered: the next
// pair loads while the current one is used. A warp skips key tiles and
// 16-key groups that lie wholly after its rows. No atomics, fixed reduction
// order: bitwise reproducible. Compiled with -DHOLES=1, query i also skips
// the keys holes[i].x .. holes[i].y - 1. Packed windows can skip the entire
// prefix, so a row may have no visible keys until a later tile.

#define FWD_ROWS (16 * FWD_WARPS)

extern "C" __global__ void __launch_bounds__(FWD_THREADS) attn_fwd(const bf16* qkv, bf16* y, float* lse, const uint2* holes, int T, int H, float c) {
  // Buffer i: key tile at shm + 2i * TILE * LD, its value tile right after.
  extern __shared__ __align__(16) bf16 shm[];
  const int qb = gridDim.x - 1 - blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int D = H * HD, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const long long stride = 3LL * D;
  const bf16* base = qkv + (long long)b * T * stride + h * HD;
  const int q0 = qb * FWD_ROWS, w0 = q0 + warp * 16;  // first row of the block, of this warp
  const int last = min(q0 + FWD_ROWS - 1, T - 1) / TILE;  // last key tile any row of the block sees

  // Queries fill the second buffer (2 TILE rows) until they are in registers.
  load_tile<FWD_THREADS, FWD_ROWS>(shm + 2 * TILE * LD, base + q0 * stride, stride, T - q0);
  load_tile<FWD_THREADS, TILE>(shm, base + D, stride, T);
  load_tile<FWD_THREADS, TILE>(shm + TILE * LD, base + 2 * D, stride, T);
  cp_commit();
  cp_wait();
  __syncthreads();
  u32 qf[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD / 16; ++kk) frag_a(qf[kk], shm + 2 * TILE * LD, warp * 16, kk * 16, lane);
  __syncthreads();

  float o[HD / 8][4];
#pragma unroll
  for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
#if HOLES
  const uint2 hole[2] = {holes[(long long)b * T + min(w0 + g, T - 1)], holes[(long long)b * T + min(w0 + g + 8, T - 1)]};
#endif

  for (int kb = 0; kb <= last; ++kb) {
    const bf16* kt = shm + (kb & 1) * 2 * TILE * LD;
    const bf16* vt = kt + TILE * LD;
    if (kb < last) {
      bf16* next = shm + ((kb + 1) & 1) * 2 * TILE * LD;
      const int k1 = (kb + 1) * TILE;
      load_tile<FWD_THREADS, TILE>(next, base + D + k1 * stride, stride, T - k1);
      load_tile<FWD_THREADS, TILE>(next + TILE * LD, base + 2 * D + k1 * stride, stride, T - k1);
    }
    cp_commit();
    const int k0 = kb * TILE;

    if (k0 <= w0 + 15) {  // some key of the tile precedes some row of the warp
      // Keys after the warp's first row need the mask; 16-key groups after its last row are skipped.
      const bool diag = k0 + TILE - 1 > w0;
      float s[TILE / 8][4];
#pragma unroll
      for (int n = 0; n < TILE / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
        for (int np = 0; np < TILE / 16; ++np) {
          if (diag && k0 + np * 16 > w0 + 15) continue;
          u32 kf[4];
          frag_bt(kf, kt, np * 16, kk * 16, lane);
          mma(s[2 * np], qf[kk], kf[0], kf[1]);
          mma(s[2 * np + 1], qf[kk], kf[2], kf[3]);
        }
      }

      // Online softmax; key j > query i, and a key in the query's hole, is masked.
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int i = w0 + g + 8 * r;
        float mx = m[r];
#pragma unroll
        for (int n = 0; n < TILE / 8; ++n) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = s[n][2 * r + e] * c;
            const int j = k0 + n * 8 + 2 * t + e;
            if (diag && j > i) v = NEG_INF;
#if HOLES
            if (j >= (int)hole[r].x && j < (int)hole[r].y) v = NEG_INF;
#endif
            s[n][2 * r + e] = v;
            mx = fmaxf(mx, v);
          }
        }
        mx = quad_max(mx);
#if HOLES
        const bool empty_prefix = mx == NEG_INF;
        const float alpha = empty_prefix ? 1.f : ex2(m[r] - mx);
#else
        const float alpha = ex2(m[r] - mx);
#endif
        m[r] = mx;
        l[r] *= alpha;
#pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
          o[n][2 * r] *= alpha;
          o[n][2 * r + 1] *= alpha;
        }
#pragma unroll
        for (int n = 0; n < TILE / 8; ++n) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
#if HOLES
            const float p = empty_prefix ? 0.f : ex2(s[n][2 * r + e] - mx);
#else
            const float p = ex2(s[n][2 * r + e] - mx);
#endif
            s[n][2 * r + e] = p;
            l[r] += p;
          }
        }
      }

      // O += P V with P straight from the score registers.
#pragma unroll
      for (int k8 = 0; k8 < TILE / 16; ++k8) {
        if (diag && k0 + k8 * 16 > w0 + 15) continue;
        u32 pf[4];
        acc_to_a(pf, s, k8);
#pragma unroll
        for (int np = 0; np < HD / 16; ++np) {
          u32 vf[4];
          frag_b(vf, vt, k8 * 16, np * 16, lane);
          mma(o[2 * np], pf, vf[0], vf[1]);
          mma(o[2 * np + 1], pf, vf[2], vf[3]);
        }
      }
    }
    cp_wait();
    __syncthreads();
  }

  l[0] = quad_sum(l[0]);
  l[1] = quad_sum(l[1]);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = w0 + g + 8 * r;
    if (i >= T) continue;
    const float inv = 1.f / l[r];
    bf16* yr = y + ((long long)b * T + i) * D + h * HD;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) *(u32*)(yr + n * 8 + 2 * t) = pack(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
    if (t == 0) lse[((long long)b * H + h) * T + i] = m[r] + log2f(l[r]);
  }
}
