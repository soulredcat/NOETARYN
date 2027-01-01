// SPDX-License-Identifier: Apache-2.0
// Gated grouped-query attention core of the backbone engine (FP32): RoPE,
// then exact attention within the slot visibility (causal, the holes of
// isolated trace steps and the RoPE window) computed tile by tile with an
// online softmax, so the T × T scores are never stored, and its adjoint,
// which rebuilds the probabilities from each query's log-sum-exp.
//
// Rows are `[seq][position]`; q, k, v, y and their gradients are
// `rows × heads × dim`, the log-sum-exp and the adjoint's `delta`
// `rows × heads`. A block owns AROWS rows (queries, or keys in attend_dkv)
// and stages tiles of AROWS rows of the other side in shared memory, rows
// padded to an odd stride so that no two threads of a warp read one bank.
// Thread (tr, tc) of a block computes a 4 × 2 block of each score tile
// (its rows 4 tr .. 4 tr + 3, the other side's rows 2 tc, 2 tc + 1) and a
// 4 × ACOLS block of each output (columns tc + 16 u). A row's sums over a
// score tile run across the 16 threads of its tr by shuffles in a fixed
// order. A tile that no row of the block sees is skipped. Every sum has a
// fixed order and no atomics are used, so results are bitwise
// reproducible.

#define NEG_INF __int_as_float(0xff800000)
#define AROWS 32
#define ATHREADS 128
// Output columns per thread: head dimensions up to 16 · ACOLS = 64.
#define ACOLS 4
// Stride of a staged tile of scores or probabilities.
#define PLD (AROWS + 1)

#define GRID_LOOP(n) for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < (n); idx += (long)gridDim.x * blockDim.x)

// Rotates each head's pairs of `x` (rows × heads × dim) by `sign` times the
// angles in `table` (positions × dim/2 × [cos, sin]).
extern "C" __global__ void rope(float* x, const float* table, const int* pos, long n, int heads, int dim, float sign) {
    int half = dim / 2;
    GRID_LOOP(n) {
        long rh = idx / half;
        int p = idx % half;
        long row = rh / heads;
        const float* cs = table + ((long)pos[row] * half + p) * 2;
        float c = cs[0], s = sign * cs[1];
        float* v = x + rh * dim + 2 * p;
        float a = v[0], b = v[1];
        v[0] = a * c - b * s;
        v[1] = a * s + b * c;
    }
}

// Whether query i (hole [h0, h1), slot position pi) sees key j (slot
// position pj) within the window (none when negative).
__device__ bool sees(int i, int j, int h0, int h1, int pi, int pj, int window) {
    return j <= i && !(h0 <= j && j < h1) && (window < 0 || pi - pj < window);
}

// The maximum and the sum of `v` over the 16 threads of a tr, the same in each.
__device__ float group_max(float v) {
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float group_sum(float v) {
    for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Stages `AROWS` rows of head `head` from row `r0` of sequence `s` of `x`
// (rows × count × dim) into `dst` with row stride `ld`, zero past the
// sequence's end.
__device__ void stage(float* dst, int ld, const float* x, long s, int r0, int T, int count, int head, int dim) {
    for (int t = threadIdx.x; t < AROWS * dim; t += ATHREADS) {
        int r = t / dim, e = t % dim, row = r0 + r;
        dst[r * ld + e] = row < T ? x[((s * T + row) * count + head) * dim + e] : 0.0f;
    }
}

// The 4 × 2 block of `a · bᵀ` over the head dimension for thread (tr, tc):
// rows 4 tr + x of `a` and 2 tc + y of `b`, both staged with stride `ld`.
__device__ void block_dots(float out[4][2], const float* a, const float* b, int ld, int dim, int tr, int tc) {
    for (int x = 0; x < 4; x++) out[x][0] = out[x][1] = 0.0f;
#pragma unroll 4
    for (int d = 0; d < dim; d++) {
        float bv[2] = {b[(2 * tc) * ld + d], b[(2 * tc + 1) * ld + d]};
#pragma unroll
        for (int x = 0; x < 4; x++) {
            float av = a[(4 * tr + x) * ld + d];
            out[x][0] += av * bv[0];
            out[x][1] += av * bv[1];
        }
    }
}

// `acc[x][u] += Σ_r w[4 tr + x][r] · m[r][tc + 16 u]` over the AROWS rows r
// of the staged weights `w` (stride PLD) and rows `m` (stride `ld`).
__device__ void block_mix(float acc[4][ACOLS], const float* w, const float* m, int ld, int dim, int tr, int tc) {
#pragma unroll 4
    for (int r = 0; r < AROWS; r++) {
        float wv[4];
#pragma unroll
        for (int x = 0; x < 4; x++) wv[x] = w[(4 * tr + x) * PLD + r];
#pragma unroll
        for (int u = 0; u < ACOLS; u++) {
            int c = tc + 16 * u;
            float mv = c < dim ? m[r * ld + c] : 0.0f;
#pragma unroll
            for (int x = 0; x < 4; x++) acc[x][u] += wv[x] * mv;
        }
    }
}

__device__ void zero_block(float acc[4][ACOLS]) {
    for (int x = 0; x < 4; x++)
        for (int u = 0; u < ACOLS; u++) acc[x][u] = 0.0f;
}

// Writes the block's columns of row `row` (of width `dim`) times `f`.
__device__ void store_row(const float* acc, float f, float* row, int dim, int tc) {
    for (int u = 0; u < ACOLS; u++) {
        int c = tc + 16 * u;
        if (c < dim) row[c] = acc[u] * f;
    }
}

// The hole and slot position of each of this thread's 4 query rows.
struct Queries {
    int h0[4], h1[4], p[4];
};

__device__ Queries queries(const int* pos, const int* hole0, const int* hole1, long s, int i0, int T, int tr) {
    Queries q;
    for (int x = 0; x < 4; x++) {
        long ri = s * T + min(i0 + 4 * tr + x, T - 1);
        q.h0[x] = hole0[ri];
        q.h1[x] = hole1[ri];
        q.p[x] = pos[ri];
    }
    return q;
}

// Which of this thread's 4 × 2 query-key pairs are seen, for queries from
// i0 and keys from j0; true when any is.
__device__ bool seen_pairs(bool vis[4][2], const Queries& q, const int* pos_s, int i0, int j0, int T, int window, int tr, int tc) {
    bool any = false;
    for (int x = 0; x < 4; x++) {
        int i = i0 + 4 * tr + x;
        for (int y = 0; y < 2; y++) {
            int j = j0 + 2 * tc + y;
            vis[x][y] = i < T && j <= i && sees(i, j, q.h0[x], q.h1[x], q.p[x], pos_s[j], window);
            any |= vis[x][y];
        }
    }
    return any;
}

// Per query row and head: y = Σ_j p_ij v_j with p the softmax of the
// scaled scores over the keys it sees, and the log-sum-exp of those
// scores. One block per (query tile, head, sequence), longest tile first.
extern "C" __global__ void __launch_bounds__(ATHREADS) attend_forward(const float* qr, const float* kr, const float* v, const int* pos, const int* hole0, const int* hole1, int T, int heads, int kvh, int dim, int window, float scale, float* y, float* lse) {
    extern __shared__ float sm[];
    const int ld = dim + 1;
    float* qs = sm;
    float* ks = qs + AROWS * ld;
    float* vs = ks + AROWS * ld;
    float* ps = vs + AROWS * ld;
    const int qt = gridDim.x - 1 - blockIdx.x, h = blockIdx.y, g = h / (heads / kvh);
    const long s = blockIdx.z;
    const int tr = threadIdx.x >> 4, tc = threadIdx.x & 15, i0 = qt * AROWS;
    const Queries q = queries(pos, hole0, hole1, s, i0, T, tr);
    stage(qs, ld, qr, s, i0, T, heads, h, dim);
    float o[4][ACOLS], m[4], l[4];
    zero_block(o);
    for (int x = 0; x < 4; x++) m[x] = NEG_INF, l[x] = 0.0f;
    const int last = min(i0 + AROWS - 1, T - 1) / AROWS;
    for (int kt = 0; kt <= last; kt++) {
        const int j0 = kt * AROWS;
        bool vis[4][2];
        if (!__syncthreads_or(seen_pairs(vis, q, pos + s * T, i0, j0, T, window, tr, tc))) continue;
        stage(ks, ld, kr, s, j0, T, kvh, g, dim);
        stage(vs, ld, v, s, j0, T, kvh, g, dim);
        __syncthreads();
        float sc[4][2];
        block_dots(sc, qs, ks, ld, dim, tr, tc);
        for (int x = 0; x < 4; x++) {
            for (int y = 0; y < 2; y++) sc[x][y] = vis[x][y] ? sc[x][y] * scale : NEG_INF;
            const float next = fmaxf(m[x], group_max(fmaxf(sc[x][0], sc[x][1])));
            const float keep = m[x] == NEG_INF ? 0.0f : expf(m[x] - next);
            float sum = 0.0f;
            for (int y = 0; y < 2; y++) {
                float p = sc[x][y] == NEG_INF ? 0.0f : expf(sc[x][y] - next);
                ps[(4 * tr + x) * PLD + 2 * tc + y] = p;
                sum += p;
            }
            l[x] = l[x] * keep + group_sum(sum);
            for (int u = 0; u < ACOLS; u++) o[x][u] *= keep;
            m[x] = next;
        }
        __syncthreads();
        block_mix(o, ps, vs, ld, dim, tr, tc);
        __syncthreads();
    }
    for (int x = 0; x < 4; x++) {
        int i = i0 + 4 * tr + x;
        if (i >= T) continue;
        long at = (s * T + i) * heads + h;
        store_row(o[x], 1.0f / l[x], y + at * dim, dim, tc);
        if (tc == 0) lse[at] = m[x] + logf(l[x]);
    }
}

// delta = dy · y per row and head (= Σ_j p_ij dp_ij), n = rows × heads.
extern "C" __global__ void attend_delta(const float* dy, const float* y, long n, int dim, float* delta) {
    GRID_LOOP(n) {
        float acc = 0.0f;
        for (int e = 0; e < dim; e++) acc += dy[idx * dim + e] * y[idx * dim + e];
        delta[idx] = acc;
    }
}

// dq_i = Σ_j ds_ij k_j with ds_ij = p_ij (dy_i · v_j − delta_i) · scale,
// the probabilities rebuilt from the log-sum-exp. Blocks as attend_forward.
extern "C" __global__ void __launch_bounds__(ATHREADS) attend_dq(const float* qr, const float* kr, const float* v, const float* dy, const float* lse, const float* delta, const int* pos, const int* hole0, const int* hole1, int T, int heads, int kvh, int dim, int window, float scale, float* dq) {
    extern __shared__ float sm[];
    const int ld = dim + 1;
    float* qs = sm;
    float* gs = qs + AROWS * ld;
    float* ks = gs + AROWS * ld;
    float* vs = ks + AROWS * ld;
    float* ds = vs + AROWS * ld;
    const int qt = gridDim.x - 1 - blockIdx.x, h = blockIdx.y, g = h / (heads / kvh);
    const long s = blockIdx.z;
    const int tr = threadIdx.x >> 4, tc = threadIdx.x & 15, i0 = qt * AROWS;
    const Queries q = queries(pos, hole0, hole1, s, i0, T, tr);
    float top[4], dd[4];
    for (int x = 0; x < 4; x++) {
        long at = (s * T + min(i0 + 4 * tr + x, T - 1)) * heads + h;
        top[x] = lse[at];
        dd[x] = delta[at];
    }
    stage(qs, ld, qr, s, i0, T, heads, h, dim);
    stage(gs, ld, dy, s, i0, T, heads, h, dim);
    float acc[4][ACOLS];
    zero_block(acc);
    const int last = min(i0 + AROWS - 1, T - 1) / AROWS;
    for (int kt = 0; kt <= last; kt++) {
        const int j0 = kt * AROWS;
        bool vis[4][2];
        if (!__syncthreads_or(seen_pairs(vis, q, pos + s * T, i0, j0, T, window, tr, tc))) continue;
        stage(ks, ld, kr, s, j0, T, kvh, g, dim);
        stage(vs, ld, v, s, j0, T, kvh, g, dim);
        __syncthreads();
        float sc[4][2], dp[4][2];
        block_dots(sc, qs, ks, ld, dim, tr, tc);
        block_dots(dp, gs, vs, ld, dim, tr, tc);
        for (int x = 0; x < 4; x++)
            for (int y = 0; y < 2; y++) {
                float p = vis[x][y] ? expf(sc[x][y] * scale - top[x]) : 0.0f;
                ds[(4 * tr + x) * PLD + 2 * tc + y] = p * (dp[x][y] - dd[x]) * scale;
            }
        __syncthreads();
        block_mix(acc, ds, ks, ld, dim, tr, tc);
        __syncthreads();
    }
    for (int x = 0; x < 4; x++) {
        int i = i0 + 4 * tr + x;
        if (i < T) store_row(acc[x], 1.0f, dq + ((s * T + i) * heads + h) * dim, dim, tc);
    }
}

// dk_j = Σ_h Σ_i ds_ij q_i and dv_j = Σ_h Σ_i p_ij dy_i over the query
// heads h of key/value head g, in the order of h, then i. One block per
// (key tile, key/value head, sequence); query tiles are staged in turn,
// and the score tiles are computed transposed, keys by queries.
extern "C" __global__ void __launch_bounds__(ATHREADS) attend_dkv(const float* qr, const float* kr, const float* v, const float* dy, const float* lse, const float* delta, const int* pos, const int* hole0, const int* hole1, int T, int heads, int kvh, int dim, int window, float scale, float* dk, float* dv) {
    extern __shared__ float sm[];
    const int ld = dim + 1;
    float* ks = sm;
    float* vs = ks + AROWS * ld;
    float* qs = vs + AROWS * ld;
    float* gs = qs + AROWS * ld;
    float* pt = gs + AROWS * ld;
    float* dt = pt + AROWS * PLD;
    float* ls = dt + AROWS * PLD;
    float* dl = ls + AROWS;
    const int kt = blockIdx.x, g = blockIdx.y, group = heads / kvh;
    const long s = blockIdx.z;
    const int tr = threadIdx.x >> 4, tc = threadIdx.x & 15, j0 = kt * AROWS;
    int pj[4];
    for (int x = 0; x < 4; x++) pj[x] = pos[s * T + min(j0 + 4 * tr + x, T - 1)];
    stage(ks, ld, kr, s, j0, T, kvh, g, dim);
    stage(vs, ld, v, s, j0, T, kvh, g, dim);
    float gk[4][ACOLS], gv[4][ACOLS];
    zero_block(gk);
    zero_block(gv);
    const int last = (T - 1) / AROWS;
    for (int h = g * group; h < (g + 1) * group; h++) {
        for (int qt = kt; qt <= last; qt++) {
            const int i0 = qt * AROWS;
            bool vis[4][2], any = false;
            for (int y = 0; y < 2; y++) {
                int i = i0 + 2 * tc + y;
                long ri = s * T + min(i, T - 1);
                int q0 = hole0[ri], q1 = hole1[ri], qp = pos[ri];
                for (int x = 0; x < 4; x++) {
                    int j = j0 + 4 * tr + x;
                    vis[x][y] = i < T && sees(i, j, q0, q1, qp, pj[x], window);
                    any |= vis[x][y];
                }
            }
            if (!__syncthreads_or(any)) continue;
            stage(qs, ld, qr, s, i0, T, heads, h, dim);
            stage(gs, ld, dy, s, i0, T, heads, h, dim);
            if (threadIdx.x < AROWS) {
                long at = (s * T + min(i0 + (int)threadIdx.x, T - 1)) * heads + h;
                ls[threadIdx.x] = lse[at];
                dl[threadIdx.x] = delta[at];
            }
            __syncthreads();
            float sc[4][2], dp[4][2];
            block_dots(sc, ks, qs, ld, dim, tr, tc);
            block_dots(dp, vs, gs, ld, dim, tr, tc);
            for (int x = 0; x < 4; x++)
                for (int y = 0; y < 2; y++) {
                    int c = 2 * tc + y;
                    float p = vis[x][y] ? expf(sc[x][y] * scale - ls[c]) : 0.0f;
                    pt[(4 * tr + x) * PLD + c] = p;
                    dt[(4 * tr + x) * PLD + c] = p * (dp[x][y] - dl[c]) * scale;
                }
            __syncthreads();
            block_mix(gv, pt, gs, ld, dim, tr, tc);
            block_mix(gk, dt, qs, ld, dim, tr, tc);
            __syncthreads();
        }
    }
    for (int x = 0; x < 4; x++) {
        int j = j0 + 4 * tr + x;
        if (j >= T) continue;
        long at = (s * T + j) * kvh + g;
        store_row(gk[x], 1.0f, dk + at * dim, dim, tc);
        store_row(gv[x], 1.0f, dv + at * dim, dim, tc);
    }
}
