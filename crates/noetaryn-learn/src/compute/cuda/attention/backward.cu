// SPDX-License-Identifier: Apache-2.0
// Causal attention, backward. With P = softmax(S), S = c' Q K^T,
// c' = 1/sqrt(HD), and dO the gradient of the output O = P V:
//   delta_i = dO_i . O_i,  dS = P o (dO V^T - delta),
//   dV = P^T dO,  dK = c' dS^T Q,  dQ = c' dS K.
// P is rebuilt from the forward pass's base-2 log-sum-exp, so no score
// matrix is ever stored. Gradients wrt keys and values are reduced over
// query tiles by one block per key tile (attn_bwd_kv); gradients wrt queries
// are reduced over key tiles by one block per query tile (attn_bwd_q). Every
// sum has one owner and a fixed order, so there are no atomics and the
// gradients are bitwise reproducible. dqkv has the layout of qkv.

// delta[b, h, i] = dO . O over head h of row (b, i); one warp per (row, head).
extern "C" __global__ void attn_delta(const bf16* y, const bf16* dy, float* delta, int T, int H, long long count) {
  const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (w >= count) return;  // whole warps leave together
  const long long n = w / H, off = n * H * HD + (w % H) * HD;
  float s = 0.f;
  for (int e = 2 * lane; e < HD; e += 64) {
    const u32 a = *(const u32*)(y + off + e), d = *(const u32*)(dy + off + e);
    s += lo_of(a) * lo_of(d) + hi_of(a) * hi_of(d);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) delta[((n / T) * H + w % H) * T + n % T] = s;
}

// One block per (key tile, head, sequence); each warp owns 16 key rows and
// walks the query tiles from the diagonal to the end of the sequence. Values
// stay in registers as A fragments; keys stay in shared memory. Query,
// output-gradient, log-sum-exp and delta tiles are double-buffered. On the
// diagonal tile a warp skips 16-query groups that lie wholly before its keys.
extern "C" __global__ void __launch_bounds__(THREADS) attn_bwd_kv(const bf16* qkv, const bf16* dy, const float* lse, const float* delta, const uint2* holes, bf16* dqkv, int T, int H, float c, float scale) {
  // Keys, then buffer i (query tile, output-gradient tile) at shm + (1 + 2i) * TILE * LD,
  // then buffer i's log-sum-exp and delta rows at rows + 2i * TILE.
  extern __shared__ __align__(16) bf16 shm[];
  const bf16* sk = shm;
  float* rows = (float*)(shm + 5 * TILE * LD);
  const int kb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int D = H * HD, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const long long stride = 3LL * D;
  const bf16* base = qkv + (long long)b * T * stride + h * HD;
  const bf16* dbase = dy + (long long)b * T * D + h * HD;
  const float* lrow = lse + ((long long)b * H + h) * T;
  const float* drow = delta + ((long long)b * H + h) * T;
  const int k0 = kb * TILE, nqb = (T + TILE - 1) / TILE;

  // Values fill the second buffer's query tile until they are in registers.
  load_tile<THREADS, TILE>(shm, base + D + k0 * stride, stride, T - k0);
  load_tile<THREADS, TILE>(shm + 3 * TILE * LD, base + 2 * D + k0 * stride, stride, T - k0);
  load_tile<THREADS, TILE>(shm + TILE * LD, base + k0 * stride, stride, T - k0);
  load_tile<THREADS, TILE>(shm + 2 * TILE * LD, dbase + (long long)k0 * D, D, T - k0);
  load_row_values(rows, lrow + k0, T - k0);
  load_row_values(rows + TILE, drow + k0, T - k0);
  cp_commit();
  cp_wait();
  __syncthreads();
  u32 vf[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD / 16; ++kk) frag_a(vf[kk], shm + 3 * TILE * LD, warp * 16, kk * 16, lane);
  __syncthreads();

  float dk[HD / 8][4], dv[HD / 8][4];
#pragma unroll
  for (int n = 0; n < HD / 8; ++n) dk[n][0] = dk[n][1] = dk[n][2] = dk[n][3] = dv[n][0] = dv[n][1] = dv[n][2] = dv[n][3] = 0.f;
  const int row = warp * 16 + g;  // this thread's key rows within the tile: row, row + 8

  for (int qb = kb; qb < nqb; ++qb) {
    const int cur = (qb - kb) & 1, q0 = qb * TILE;
    const bf16* sq = shm + (1 + 2 * cur) * TILE * LD;
    const bf16* sd = sq + TILE * LD;
    const float* sl = rows + 2 * cur * TILE;
    const float* sdl = sl + TILE;
    if (qb + 1 < nqb) {
      const int q1 = q0 + TILE;
      bf16* nq = shm + (3 - 2 * cur) * TILE * LD;
      load_tile<THREADS, TILE>(nq, base + q1 * stride, stride, T - q1);
      load_tile<THREADS, TILE>(nq + TILE * LD, dbase + (long long)q1 * D, D, T - q1);
      load_row_values(rows + 2 * (1 - cur) * TILE, lrow + q1, T - q1);
      load_row_values(rows + 2 * (1 - cur) * TILE + TILE, drow + q1, T - q1);
    }
    cp_commit();
    const bool diag = qb == kb;

    // S^T = K Q^T and dP^T = V dO^T for 16 keys x 64 queries.
    float s[TILE / 8][4], dp[TILE / 8][4];
#pragma unroll
    for (int n = 0; n < TILE / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = dp[n][0] = dp[n][1] = dp[n][2] = dp[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      u32 ka[4];
      frag_a(ka, sk, warp * 16, kk * 16, lane);
#pragma unroll
      for (int np = 0; np < TILE / 16; ++np) {
        if (diag && np < warp) continue;
        u32 qb4[4], db4[4];
        frag_bt(qb4, sq, np * 16, kk * 16, lane);
        frag_bt(db4, sd, np * 16, kk * 16, lane);
        mma(s[2 * np], ka, qb4[0], qb4[1]);
        mma(s[2 * np + 1], ka, qb4[2], qb4[3]);
        mma(dp[2 * np], vf[kk], db4[0], db4[1]);
        mma(dp[2 * np + 1], vf[kk], db4[2], db4[3]);
      }
    }

    // P^T and dS^T; column i is a query, row j a key; i < T and j <= i are
    // kept, unless j is in the hole of query i.
    const bool edge = diag || q0 + TILE > T;
#pragma unroll
    for (int n = 0; n < TILE / 8; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int ci = n * 8 + 2 * t + e;
        const float L = sl[ci], Dl = sdl[ci];
#if HOLES
        const uint2 hq = holes[(long long)b * T + min(q0 + ci, T - 1)];
#endif
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          bool ok = !edge || (q0 + ci < T && k0 + row + 8 * r <= q0 + ci);
#if HOLES
          ok = ok && !(k0 + row + 8 * r >= (int)hq.x && k0 + row + 8 * r < (int)hq.y);
#endif
          const float p = ok ? ex2(s[n][2 * r + e] * c - L) : 0.f;
          s[n][2 * r + e] = p;
          dp[n][2 * r + e] = p * (dp[n][2 * r + e] - Dl);
        }
      }
    }

    // dV += P^T dO and dK += dS^T Q, both A operands straight from registers.
#pragma unroll
    for (int k8 = 0; k8 < TILE / 16; ++k8) {
      if (diag && k8 < warp) continue;
      u32 pa[4], da[4];
      acc_to_a(pa, s, k8);
      acc_to_a(da, dp, k8);
#pragma unroll
      for (int np = 0; np < HD / 16; ++np) {
        u32 db4[4], qb4[4];
        frag_b(db4, sd, k8 * 16, np * 16, lane);
        frag_b(qb4, sq, k8 * 16, np * 16, lane);
        mma(dv[2 * np], pa, db4[0], db4[1]);
        mma(dv[2 * np + 1], pa, db4[2], db4[3]);
        mma(dk[2 * np], da, qb4[0], qb4[1]);
        mma(dk[2 * np + 1], da, qb4[2], qb4[3]);
      }
    }
    cp_wait();
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int j = k0 + row + 8 * r;
    if (j >= T) continue;
    bf16* out = dqkv + ((long long)b * T + j) * stride + h * HD + 2 * t;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
      *(u32*)(out + D + n * 8) = pack(dk[n][2 * r] * scale, dk[n][2 * r + 1] * scale);
      *(u32*)(out + 2 * D + n * 8) = pack(dv[n][2 * r], dv[n][2 * r + 1]);
    }
  }
}

// One block per (query tile, head, sequence), longest first; each warp owns
// 16 query rows, holds their queries and output gradients as A fragments, and
// walks the key tiles up to the diagonal. Key and value tiles are
// double-buffered. On the diagonal tile a warp skips 16-key groups that lie
// wholly after its queries.
extern "C" __global__ void __launch_bounds__(THREADS) attn_bwd_q(const bf16* qkv, const bf16* dy, const float* lse, const float* delta, const uint2* holes, bf16* dqkv, int T, int H, float c, float scale) {
  // Buffer i: key tile at shm + 2i * TILE * LD, its value tile right after.
  extern __shared__ __align__(16) bf16 shm[];
  const int qb = gridDim.x - 1 - blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int D = H * HD, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const long long stride = 3LL * D;
  const bf16* base = qkv + (long long)b * T * stride + h * HD;
  const int q0 = qb * TILE, row = warp * 16 + g;

  // Queries and output gradients fill the second buffer until they are in registers.
  load_tile<THREADS, TILE>(shm + 2 * TILE * LD, base + q0 * stride, stride, T - q0);
  load_tile<THREADS, TILE>(shm + 3 * TILE * LD, dy + ((long long)b * T + q0) * D + h * HD, D, T - q0);
  load_tile<THREADS, TILE>(shm, base + D, stride, T);
  load_tile<THREADS, TILE>(shm + TILE * LD, base + 2 * D, stride, T);
  cp_commit();
  cp_wait();
  __syncthreads();
  u32 qf[HD / 16][4], df[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD / 16; ++kk) {
    frag_a(qf[kk], shm + 2 * TILE * LD, warp * 16, kk * 16, lane);
    frag_a(df[kk], shm + 3 * TILE * LD, warp * 16, kk * 16, lane);
  }
  __syncthreads();
  float L[2], Dl[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = q0 + row + 8 * r;
    const long long at = ((long long)b * H + h) * T + i;
    L[r] = i < T ? lse[at] : 0.f;
    Dl[r] = i < T ? delta[at] : 0.f;
  }

#if HOLES
  const uint2 hole[2] = {holes[(long long)b * T + min(q0 + row, T - 1)], holes[(long long)b * T + min(q0 + row + 8, T - 1)]};
#endif
  float dq[HD / 8][4];
#pragma unroll
  for (int n = 0; n < HD / 8; ++n) dq[n][0] = dq[n][1] = dq[n][2] = dq[n][3] = 0.f;

  for (int kb = 0; kb <= qb; ++kb) {
    const bf16* kt = shm + (kb & 1) * 2 * TILE * LD;
    const bf16* vt = kt + TILE * LD;
    if (kb < qb) {
      bf16* next = shm + ((kb + 1) & 1) * 2 * TILE * LD;
      const int k1 = (kb + 1) * TILE;
      load_tile<THREADS, TILE>(next, base + D + k1 * stride, stride, T - k1);
      load_tile<THREADS, TILE>(next + TILE * LD, base + 2 * D + k1 * stride, stride, T - k1);
    }
    cp_commit();
    const bool diag = kb == qb;

    // S = Q K^T and dP = dO V^T for 16 queries x 64 keys.
    float s[TILE / 8][4], dp[TILE / 8][4];
#pragma unroll
    for (int n = 0; n < TILE / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = dp[n][0] = dp[n][1] = dp[n][2] = dp[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
      for (int np = 0; np < TILE / 16; ++np) {
        if (diag && np > warp) continue;
        u32 kb4[4], vb4[4];
        frag_bt(kb4, kt, np * 16, kk * 16, lane);
        frag_bt(vb4, vt, np * 16, kk * 16, lane);
        mma(s[2 * np], qf[kk], kb4[0], kb4[1]);
        mma(s[2 * np + 1], qf[kk], kb4[2], kb4[3]);
        mma(dp[2 * np], df[kk], vb4[0], vb4[1]);
        mma(dp[2 * np + 1], df[kk], vb4[2], vb4[3]);
      }
    }

    // dS = P o (dP - delta); on the diagonal tile, key j > query i is masked,
    // and on every tile a key in the query's hole.
#pragma unroll
    for (int n = 0; n < TILE / 8; ++n) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          bool ok = !diag || n * 8 + 2 * t + e <= row + 8 * r;
#if HOLES
          const int j = kb * TILE + n * 8 + 2 * t + e;
          ok = ok && !(j >= (int)hole[r].x && j < (int)hole[r].y);
#endif
          const float p = ok ? ex2(s[n][2 * r + e] * c - L[r]) : 0.f;
          s[n][2 * r + e] = p * (dp[n][2 * r + e] - Dl[r]);
        }
      }
    }

    // dQ += dS K.
#pragma unroll
    for (int k8 = 0; k8 < TILE / 16; ++k8) {
      if (diag && k8 > warp) continue;
      u32 da[4];
      acc_to_a(da, s, k8);
#pragma unroll
      for (int np = 0; np < HD / 16; ++np) {
        u32 kb4[4];
        frag_b(kb4, kt, k8 * 16, np * 16, lane);
        mma(dq[2 * np], da, kb4[0], kb4[1]);
        mma(dq[2 * np + 1], da, kb4[2], kb4[3]);
      }
    }
    cp_wait();
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = q0 + row + 8 * r;
    if (i >= T) continue;
    bf16* out = dqkv + ((long long)b * T + i) * stride + h * HD + 2 * t;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) *(u32*)(out + n * 8) = pack(dq[n][2 * r] * scale, dq[n][2 * r + 1] * scale);
  }
}
