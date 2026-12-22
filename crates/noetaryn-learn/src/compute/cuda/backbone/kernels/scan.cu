// SPDX-License-Identifier: Apache-2.0
// The Gated DeltaNet-2 state recurrence of the backbone engine (FP32) as a
// scan, with its reverse-time adjoint: `S̄ = α ⊙ S_prev`,
// `r = S̄ᵀ(b ⊙ k)`, `S = S̄ + k (w v − r)ᵀ`, `o = Sᵀ q`.
//
// Every value column of a head's state is a recurrence of its own, so a
// head spreads over blocks of C columns
// (`block = (sequence · H + head) · blocks + column block`). Thread `tid`
// keeps CPT key channels (`g·CPT..`, `g = tid % G`) of column `tid / G` of
// its block in registers, so sums over key channels are shuffles within a
// group of G lanes; lanes beyond the block's columns pad it to whole
// warps. A token continues from the token before it or, as the first
// token of a later isolated trace step, from the latest branch token (the
// token before the trace), whose state the thread also keeps.
//
// Only the state and the branch state at the end of every segment of
// SEGMENT tokens are stored. The adjoint recomputes a segment's states
// from them into scratch memory, each thread its own entries, and runs the
// segment in reverse. Its sums over value columns are shuffles within a
// warp, then go through shared memory, where the block adds them up over
// its warps; recur_reduce adds them up over column blocks. Every order is
// fixed, so results are deterministic.

#define CPT 8
#define SEGMENT 16
// Threads per block of the scan kernels, at most.
#define SCAN_THREADS 128

#define GRID_LOOP(n) for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < (n); idx += (long)gridDim.x * blockDim.x)

// Lanes per value column: the smallest power of two holding K / CPT.
__device__ int channel_groups(int K) {
    int G = 1;
    while (G * CPT < K) G *= 2;
    return G;
}

// Sum over the G lanes of a group (the key channels of one value column).
__device__ float sum_channels(float x, int G) {
    for (int o = G / 2; o > 0; o /= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// Sum over the lanes of a warp that hold the same key channels.
__device__ float sum_columns(float x, int G) {
    for (int o = G; o < 32; o *= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// The update's input `w v − r` (one rounding) and the update `α x + k z`,
// rounded the same way wherever they are computed, so the adjoint's
// recomputation reproduces the scan's states bit for bit.
__device__ float innovation(float w, float v, float r) {
    return __fmaf_rn(w, v, -r);
}

__device__ float updated(float a, float x, float k, float z) {
    return __fmaf_rn(a, x, __fmul_rn(k, z));
}

// A thread's place: the block's sequence, head and column block; the
// thread's lane group, column in the block and column in the head.
struct Place {
    long s;
    int h, b, g, c, j;
    bool col;
};

__device__ Place place(int H, int K, int V, int C) {
    int G = channel_groups(K), nb = (V + C - 1) / C;
    long blk = blockIdx.x;
    Place at;
    at.s = blk / nb / H;
    at.h = blk / nb % H;
    at.b = blk % nb;
    at.g = threadIdx.x % G;
    at.c = threadIdx.x / G;
    at.j = at.b * C + at.c;
    at.col = at.c < C && at.j < V;
    return at;
}

// Element `i` of a thread's key channels of one row and head (`at` is the
// row-head offset plus the thread's first channel), zero beyond K.
__device__ float key(const float* __restrict__ x, long at, int i, bool in) {
    return in ? __ldg(x + at + i) : 0.0f;
}

// Per segment but the last, the state and the branch state
// (`keep[block][segment][2][CPT][threads]`).
__device__ long kept(int segment, int segs) {
    return ((long)blockIdx.x * segs + segment) * 2 * CPT * blockDim.x;
}

// Writes `out` and `r` per value and the stored states.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS) recur_scan(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ erase, const float* __restrict__ write, const float* __restrict__ alpha, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, int C, float* __restrict__ out, float* __restrict__ r, float* __restrict__ keep) {
    Place at = place(H, K, V, C);
    int G = channel_groups(K), tid = threadIdx.x, n = blockDim.x, segs = (T + SEGMENT - 1) / SEGMENT;
    float S[CPT], B[CPT];
    for (int i = 0; i < CPT; i++) S[i] = B[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        long row = at.s * T + t, ko = (row * H + at.h) * K + at.g * CPT, vo = (row * H + at.h) * V + at.j;
        int p = __ldg(pred + row);
        float rr = 0.0f;
#pragma unroll
        for (int i = 0; i < CPT; i++) {
            bool in = at.g * CPT + i < K;
            S[i] = p < 0 ? 0.0f : (p == row - 1 ? S[i] : B[i]);
            if (in) rr += key(alpha, ko, i, in) * S[i] * (key(erase, ko, i, in) * key(k, ko, i, in));
        }
        rr = sum_channels(rr, G);
        float z = at.col ? innovation(__ldg(write + vo), __ldg(v + vo), rr) : -rr, o = 0.0f;
#pragma unroll
        for (int i = 0; i < CPT; i++) {
            bool in = at.g * CPT + i < K;
            S[i] = in ? updated(key(alpha, ko, i, in), S[i], key(k, ko, i, in), z) : 0.0f;
            if (in) o += S[i] * key(q, ko, i, in);
        }
        o = sum_channels(o, G);
        if (at.g == 0 && at.col) {
            out[vo] = o;
            r[vo] = rr;
        }
        if (__ldg(branch + row))
            for (int i = 0; i < CPT; i++) B[i] = S[i];
        if ((t + 1) % SEGMENT == 0 && t + 1 < T) {
            long e = kept(t / SEGMENT, segs);
            for (int i = 0; i < CPT; i++) {
                keep[e + i * n + tid] = S[i];
                keep[e + (CPT + i) * n + tid] = B[i];
            }
        }
    }
}

// The inputs of the adjoint, for its per-token helpers.
struct Inputs {
    const float* __restrict__ dout;
    const float* __restrict__ q;
    const float* __restrict__ k;
    const float* __restrict__ v;
    const float* __restrict__ erase;
    const float* __restrict__ write;
    const float* __restrict__ alpha;
    const int* __restrict__ pred;
    const int* __restrict__ branch;
    const float* __restrict__ r;
    int H, K, V;
};

// One token of the recomputation, from the stored `r`.
__device__ void advance(float* S, float* B, const Inputs& in, long row, Place at) {
    long ko = (row * in.H + at.h) * in.K + at.g * CPT, vo = (row * in.H + at.h) * in.V + at.j;
    int p = __ldg(in.pred + row);
    float z = at.col ? innovation(__ldg(in.write + vo), __ldg(in.v + vo), __ldg(in.r + vo)) : 0.0f;
#pragma unroll
    for (int i = 0; i < CPT; i++) {
        bool on = at.g * CPT + i < in.K;
        float x = p < 0 ? 0.0f : (p == row - 1 ? S[i] : B[i]);
        S[i] = on ? updated(key(in.alpha, ko, i, on), x, key(in.k, ko, i, on), z) : 0.0f;
    }
    if (__ldg(in.branch + row))
        for (int i = 0; i < CPT; i++) B[i] = S[i];
}

// The adjoint of recur_scan. `seg` holds each block's recomputed states
// (`[block][SEGMENT][CPT][threads]`); shared memory holds 4 × warps × K
// sums. Writes the gradients of the write gate and v
// per value, and per row, head and block of columns the block's sums for
// the gradients of q, k, the erase gate and α per key channel
// (`part[row][head][block][4][K]`), which recur_reduce adds up.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS) recur_adjoint(const float* __restrict__ dout, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ erase, const float* __restrict__ write, const float* __restrict__ alpha, const int* __restrict__ pred, const int* __restrict__ branch, const float* __restrict__ r, const float* __restrict__ keep, int T, int H, int K, int V, int C, float* __restrict__ seg, float* __restrict__ part, float* __restrict__ dwrite, float* __restrict__ dv) {
    extern __shared__ float sums[];
    float* mine = seg + blockIdx.x * (long)SEGMENT * CPT * blockDim.x;
    Inputs in = {dout, q, k, v, erase, write, alpha, pred, branch, r, H, K, V};
    Place at = place(H, K, V, C);
    int G = channel_groups(K), tid = threadIdx.x, n = blockDim.x, lane = tid % 32, warp = tid / 32, warps = n / 32;
    int nb = (V + C - 1) / C, segs = (T + SEGMENT - 1) / SEGMENT;
    // State gradient of this thread's entries, and the gradient sent to the latest branch token.
    float D[CPT], A[CPT];
    for (int i = 0; i < CPT; i++) D[i] = A[i] = 0.0f;
    for (int sg = segs - 1; sg >= 0; sg--) {
        int count = min(SEGMENT, T - sg * SEGMENT);
        long first = at.s * T + sg * SEGMENT, entry = sg > 0 ? kept(sg - 1, segs) : -1;
        float S[CPT], B[CPT];
        for (int i = 0; i < CPT; i++) {
            S[i] = entry < 0 ? 0.0f : keep[entry + i * n + tid];
            B[i] = entry < 0 ? 0.0f : keep[entry + (CPT + i) * n + tid];
        }
        for (int u = 0; u < count; u++) {
            advance(S, B, in, first + u, at);
            for (int i = 0; i < CPT; i++) mine[(u * CPT + i) * n + tid] = S[i];
        }
        for (int u = count - 1; u >= 0; u--) {
            long row = first + u;
            long ko = (row * H + at.h) * K + at.g * CPT, vo = (row * H + at.h) * V + at.j;
            int p = __ldg(pred + row);
            bool jump = p >= 0 && p != row - 1, br = __ldg(branch + row);
            float go = at.col ? __ldg(dout + vo) : 0.0f, wr = at.col ? __ldg(write + vo) : 0.0f, vv = at.col ? __ldg(v + vo) : 0.0f;
            float z = at.col ? innovation(wr, vv, __ldg(r + vo)) : 0.0f, dz = 0.0f;
#pragma unroll
            for (int i = 0; i < CPT; i++) {
                if (br) {
                    D[i] += A[i];
                    A[i] = 0.0f;
                }
                bool on = at.g * CPT + i < K;
                D[i] += key(q, ko, i, on) * go;
                dz += D[i] * key(k, ko, i, on);
            }
            dz = sum_channels(dz, G);
            if (at.g == 0 && at.col) {
                dwrite[vo] = dz * vv;
                dv[vo] = dz * wr;
            }
#pragma unroll
            for (int i = 0; i < CPT; i++) {
                bool on = at.g * CPT + i < K;
                float a = key(alpha, ko, i, on), kk = key(k, ko, i, on), e = key(erase, ko, i, on);
                float sn = mine[(u * CPT + i) * n + tid], sp;
                if (p < 0) sp = 0.0f;
                else if (!jump) sp = u > 0 ? mine[((u - 1) * CPT + i) * n + tid] : keep[entry + i * n + tid];
                else sp = p >= first ? mine[((p - first) * CPT + i) * n + tid] : keep[entry + (CPT + i) * n + tid];
                float ds = D[i] - e * kk * dz;
                float terms[4] = {sn * go, D[i] * z, -a * sp * dz, ds * sp};
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    float y = sum_columns(terms[m], G);
                    if (lane < G && on) sums[(m * warps + warp) * K + at.g * CPT + i] = y;
                }
                D[i] = a * ds;
                if (jump) {
                    A[i] += D[i];
                    D[i] = 0.0f;
                } else if (p < 0) {
                    D[i] = 0.0f;
                }
            }
            __syncthreads();
            for (int x = tid; x < 4 * K; x += n) {
                float acc = 0.0f;
                for (int y = 0; y < warps; y++) acc += sums[(x / K * warps + y) * K + x % K];
                part[((row * H + at.h) * nb + at.b) * 4 * K + x] = acc;
            }
            __syncthreads();
        }
    }
}

// Adds up recur_adjoint's sums over the blocks of value columns, in block
// order, into the gradients of q, k (directly and through `b ⊙ k`), the
// erase gate and α per row, head and key channel.
extern "C" __global__ void recur_reduce(const float* part, const float* k, const float* erase, long n, int K, int nb, float* dq, float* dk, float* derase, float* dalpha) {
    GRID_LOOP(n) {
        long rh = idx / K;
        int ch = idx % K;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; b++)
            for (int m = 0; m < 4; m++) sum[m] += part[((rh * nb + b) * 4 + m) * K + ch];
        dq[idx] = sum[0];
        dk[idx] = sum[1] + sum[2] * erase[idx];
        derase[idx] = sum[2] * k[idx];
        dalpha[idx] = sum[3];
    }
}
