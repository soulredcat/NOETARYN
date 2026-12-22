// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet-2 mixer kernels of the backbone engine (FP32): the
// depthwise causal convolution along each token's visible chain, the gate
// and decay activations, and the state recurrence as a scan with its
// reverse-time adjoint.
//
// The scan runs one block per (sequence, head). Thread `tid` keeps CPT key
// channels (`g·CPT..`, `g = tid % G`, `G = K / CPT`) of value column
// `j = tid / G` of the state in registers, so the sums over key channels
// are shuffles within a group of G lanes. A token continues from the token
// before it, or, as the first token of a later isolated trace step, from
// the latest branch token (the token before the trace), whose state the
// thread also keeps. Only the state and the branch state at the end of
// every segment of L tokens are stored; the adjoint recomputes a
// segment's states from them, each thread its own entries, and runs the
// segment in reverse. Its sums over value columns go through shared
// memory in a fixed order, so results are deterministic.

#define MAX_TAPS 16

#define GRID_LOOP(n) for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < (n); idx += (long)gridDim.x * blockDim.x)

__device__ float sigmoidf(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

// `y[i,c] = Σ_τ w[c,τ] x[a_τ(i), c]` along the predecessor chain.
extern "C" __global__ void conv_forward(const float* x, const float* w, const int* pred, int rows, int ch, int taps, float* y) {
    GRID_LOOP((long)rows * ch) {
        int c = idx % ch;
        long at = idx / ch;
        float acc = 0.0f;
        for (int tau = 0; tau < taps && at >= 0; tau++) {
            acc += w[c * taps + tau] * x[at * ch + c];
            at = pred[at];
        }
        y[idx] = acc;
    }
}

// Adjoint of conv_forward, one thread per sequence and channel: overwrites
// `dx` and writes the sequence's tap gradients into `dw` (seqs × ch × taps).
extern "C" __global__ void conv_backward(const float* dy, const float* x, const float* w, const int* pred, int seqs, int T, int ch, int taps, float* dx, float* dw) {
    GRID_LOOP((long)seqs * ch) {
        int c = idx % ch;
        long s = idx / ch;
        float acc[MAX_TAPS];
        for (int tau = 0; tau < taps; tau++) acc[tau] = 0.0f;
        for (int i = 0; i < T; i++) dx[(s * T + i) * ch + c] = 0.0f;
        for (int i = 0; i < T; i++) {
            long row = s * T + i, at = row;
            float g = dy[row * ch + c];
            for (int tau = 0; tau < taps && at >= 0; tau++) {
                dx[at * ch + c] += w[c * taps + tau] * g;
                acc[tau] += g * x[at * ch + c];
                at = pred[at];
            }
        }
        for (int tau = 0; tau < taps; tau++) dw[idx * taps + tau] = acc[tau];
    }
}

// `y = silu(x)` (kind 1) or `σ(x)` (kind 0).
extern "C" __global__ void act_forward(const float* x, long n, int kind, float* y) {
    GRID_LOOP(n) {
        float s = sigmoidf(x[idx]);
        y[idx] = kind ? x[idx] * s : s;
    }
}

// Adjoints: `dx = dy · silu'(z)` (kind 1, `z` the input) or
// `dy · s (1 − s)` (kind 0, `z` the output `s`).
extern "C" __global__ void act_backward(const float* dy, const float* z, long n, int kind, float* dx) {
    GRID_LOOP(n) {
        float v = z[idx];
        if (kind) {
            float s = sigmoidf(v);
            dx[idx] = dy[idx] * s * (1.0f + v * (1.0f - s));
        } else {
            dx[idx] = dy[idx] * v * (1.0f - v);
        }
    }
}

// `u = pre + bias`, `decay = −exp(a_log[head]) · softplus(u)`, `α = exp(decay)`
// over `hk = heads · K` channels per row.
extern "C" __global__ void decay_forward(const float* pre, const float* bias, const float* a_log, long n, int hk, int K, float* u, float* decay, float* alpha) {
    GRID_LOOP(n) {
        int ch = idx % hk;
        float z = pre[idx] + bias[ch];
        float sp = fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)));
        float dc = -expf(a_log[ch / K]) * sp;
        u[idx] = z;
        decay[idx] = dc;
        alpha[idx] = expf(dc);
    }
}

// Adjoint of decay_forward: `du` (also the bias gradient per row) and each
// element's contribution to its head's `a_log` gradient.
extern "C" __global__ void decay_backward(const float* dalpha, const float* alpha, const float* decay, const float* u, const float* a_log, long n, int hk, int K, float* du, float* da) {
    GRID_LOOP(n) {
        int ch = idx % hk;
        float dd = dalpha[idx] * alpha[idx];
        da[idx] = dd * decay[idx];
        du[idx] = -expf(a_log[ch / K]) * dd * sigmoidf(u[idx]);
    }
}

// `dst[g] += Σ_{c < size} src[g · size + c]`.
extern "C" __global__ void group_sum(const float* src, int groups, int size, float* dst) {
    GRID_LOOP(groups) {
        float acc = 0.0f;
        for (int c = 0; c < size; c++) acc += src[idx * size + c];
        dst[idx] += acc;
    }
}

#define CPT 8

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

// Element `i` of a thread's key channels of one token and head (`at` is
// the token-head offset plus the thread's first channel), zero beyond K.
__device__ float key(const float* x, long at, int i, bool in) {
    return in ? x[at + i] : 0.0f;
}

// Threads per block of the scan kernels, at most: 128 registers a thread.
#define SCAN_THREADS 512

// The recurrence: `S̄ = α ⊙ S_prev`, `r = S̄ᵀ(b ⊙ k)`,
// `S = S̄ + k (w v − r)ᵀ`, `o = Sᵀ q`. Writes `out` and `r` per value, and
// per segment but the last the state and the branch state
// (`keep[block][segment][2][CPT][threads]`). Lanes beyond V pad the block
// to whole warps.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS) recur_scan(const float* q, const float* k, const float* v, const float* erase, const float* write, const float* alpha, const int* pred, const int* branch, int T, int H, int K, int V, int L, float* out, float* r, float* keep) {
    int G = channel_groups(K), tid = threadIdx.x, g = tid % G, j = tid / G, n = blockDim.x, h = blockIdx.x % H;
    bool col = j < V;
    long blk = blockIdx.x, s = blk / H;
    int segs = (T + L - 1) / L;
    float S[CPT], B[CPT];
    for (int i = 0; i < CPT; i++) S[i] = B[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        long row = s * T + t, ko = (row * H + h) * K + g * CPT, vo = (row * H + h) * V + j;
        int p = pred[row];
        float rr = 0.0f;
        for (int i = 0; i < CPT; i++) {
            bool in = g * CPT + i < K;
            S[i] = p < 0 ? 0.0f : (p == row - 1 ? S[i] : B[i]);
            rr += key(alpha, ko, i, in) * S[i] * (key(erase, ko, i, in) * key(k, ko, i, in));
        }
        rr = sum_channels(rr, G);
        float z = (col ? write[vo] * v[vo] : 0.0f) - rr, o = 0.0f;
        for (int i = 0; i < CPT; i++) {
            bool in = g * CPT + i < K;
            S[i] = key(alpha, ko, i, in) * S[i] + key(k, ko, i, in) * z;
            o += S[i] * key(q, ko, i, in);
        }
        o = sum_channels(o, G);
        if (g == 0 && col) {
            out[vo] = o;
            r[vo] = rr;
        }
        if (branch[row])
            for (int i = 0; i < CPT; i++) B[i] = S[i];
        if ((t + 1) % L == 0 && t + 1 < T) {
            long at = (blk * segs + t / L) * 2 * CPT * n;
            for (int i = 0; i < CPT; i++) {
                keep[at + i * n + tid] = S[i];
                keep[at + (CPT + i) * n + tid] = B[i];
            }
        }
    }
}

// The adjoint of recur_scan. `seg` holds each block's recomputed states
// (`[block][L][CPT][threads]`); shared memory holds 4 × warps × K sums.
// Writes the gradients of q, k, the erase gate and α per key channel, and
// of the write gate and v per value.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS) recur_adjoint(const float* dout, const float* q, const float* k, const float* v, const float* erase, const float* write, const float* alpha, const int* pred, const int* branch, const float* r, const float* keep, int T, int H, int K, int V, int L, float* seg, float* dq, float* dk, float* derase, float* dalpha, float* dwrite, float* dv) {
    extern __shared__ float red[];
    int G = channel_groups(K), tid = threadIdx.x, g = tid % G, j = tid / G, n = blockDim.x, h = blockIdx.x % H;
    int lane = tid % 32, warp = tid / 32, warps = n / 32;
    bool col = j < V;
    long blk = blockIdx.x, s = blk / H;
    int segs = (T + L - 1) / L;
    float* mine = seg + blk * (long)L * CPT * n;
    // State gradient of this thread's entries, and the gradient sent to the latest branch token.
    float D[CPT], A[CPT];
    for (int i = 0; i < CPT; i++) D[i] = A[i] = 0.0f;
    for (int sg = segs - 1; sg >= 0; sg--) {
        int t0 = sg * L, t1 = min(T, t0 + L);
        long entry = sg > 0 ? (blk * segs + sg - 1) * 2 * CPT * n : -1, first = s * T + t0;
        float S[CPT], B[CPT];
        for (int i = 0; i < CPT; i++) {
            S[i] = entry < 0 ? 0.0f : keep[entry + i * n + tid];
            B[i] = entry < 0 ? 0.0f : keep[entry + (CPT + i) * n + tid];
        }
        for (int t = t0; t < t1; t++) {
            long row = s * T + t, ko = (row * H + h) * K + g * CPT, vo = (row * H + h) * V + j;
            int p = pred[row];
            float z = col ? write[vo] * v[vo] - r[vo] : 0.0f;
            for (int i = 0; i < CPT; i++) {
                bool in = g * CPT + i < K;
                float P = p < 0 ? 0.0f : (p == row - 1 ? S[i] : B[i]);
                S[i] = key(alpha, ko, i, in) * P + key(k, ko, i, in) * z;
                mine[((t - t0) * CPT + i) * n + tid] = S[i];
            }
            if (branch[row])
                for (int i = 0; i < CPT; i++) B[i] = S[i];
        }
        for (int t = t1 - 1; t >= t0; t--) {
            long row = s * T + t, ko = (row * H + h) * K + g * CPT, vo = (row * H + h) * V + j;
            int p = pred[row];
            bool jump = p >= 0 && p != row - 1;
            float go = col ? dout[vo] : 0.0f, z = col ? write[vo] * v[vo] - r[vo] : 0.0f, dz = 0.0f;
            for (int i = 0; i < CPT; i++) {
                if (branch[row]) {
                    D[i] += A[i];
                    A[i] = 0.0f;
                }
                bool in = g * CPT + i < K;
                D[i] += key(q, ko, i, in) * go;
                dz += D[i] * key(k, ko, i, in);
            }
            dz = sum_channels(dz, G);
            if (g == 0 && col) {
                dwrite[vo] = dz * v[vo];
                dv[vo] = dz * write[vo];
            }
            for (int i = 0; i < CPT; i++) {
                bool in = g * CPT + i < K;
                float st = mine[((t - t0) * CPT + i) * n + tid], sp, a = key(alpha, ko, i, in);
                if (p < 0) sp = 0.0f;
                else if (!jump) sp = t > t0 ? mine[((t - 1 - t0) * CPT + i) * n + tid] : keep[entry + i * n + tid];
                else sp = p >= first ? mine[((p - first) * CPT + i) * n + tid] : keep[entry + (CPT + i) * n + tid];
                float ds = D[i] - key(erase, ko, i, in) * key(k, ko, i, in) * dz;
                float sums[4] = {st * go, D[i] * z, -a * sp * dz, ds * sp};
                for (int m = 0; m < 4; m++) {
                    float y = sum_columns(sums[m], G);
                    if (lane < G && in) red[(m * warps + warp) * K + g * CPT + i] = y;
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
            for (int ch = tid; ch < K; ch += n) {
                float gq = 0.0f, gk = 0.0f, de = 0.0f, da = 0.0f;
                for (int w = 0; w < warps; w++) {
                    gq += red[(0 * warps + w) * K + ch];
                    gk += red[(1 * warps + w) * K + ch];
                    de += red[(2 * warps + w) * K + ch];
                    da += red[(3 * warps + w) * K + ch];
                }
                long c = (row * H + h) * K + ch;
                dq[c] = gq;
                dk[c] = gk + de * erase[c];
                derase[c] = de * k[c];
                dalpha[c] = da;
            }
            __syncthreads();
        }
    }
}
