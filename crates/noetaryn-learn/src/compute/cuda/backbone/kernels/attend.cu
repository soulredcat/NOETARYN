// SPDX-License-Identifier: Apache-2.0
// Gated grouped-query attention core of the backbone engine (FP32): RoPE,
// causal scores within the slot visibility (isolated trace steps and the
// RoPE window), row softmax, the value mixture and their adjoints. A batch
// holds `seqs` sequences of `T` rows; probabilities are stored
// `[seq][head][query][key]`. Every output element is computed by one
// thread in a fixed order (no atomics).

#define NEG_INF __int_as_float(0xff800000)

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

__device__ bool visible(const int* pos, const int* hole0, const int* hole1, long ri, long rj, int i, int j, int window) {
    return j <= i && !(hole0[ri] <= j && j < hole1[ri]) && (window < 0 || pos[ri] - pos[rj] < window);
}

// Scaled scores `q_i · k_j / sqrt(dim)`, or −∞ where key j is not visible.
extern "C" __global__ void scores(const float* qr, const float* kr, const int* pos, const int* hole0, const int* hole1, int seqs, int T, int heads, int kvh, int dim, int window, float scale, float* probs) {
    long n = (long)seqs * heads * T * T;
    int group = heads / kvh;
    GRID_LOOP(n) {
        int j = idx % T, i = (idx / T) % T, h = (idx / ((long)T * T)) % heads;
        long s = idx / ((long)T * T * heads);
        long ri = s * T + i, rj = s * T + j;
        float out = NEG_INF;
        if (visible(pos, hole0, hole1, ri, rj, i, j, window)) {
            const float* q = qr + (ri * heads + h) * dim;
            const float* k = kr + (rj * kvh + h / group) * dim;
            float acc = 0.0f;
            for (int e = 0; e < dim; e++) acc += q[e] * k[e];
            out = acc * scale;
        }
        probs[idx] = out;
    }
}

// Softmax of each row of `T` scores, in place.
extern "C" __global__ void softmax_rows(float* probs, long rows, int T) {
    GRID_LOOP(rows) {
        float* p = probs + idx * T;
        float m = NEG_INF;
        for (int j = 0; j < T; j++) m = fmaxf(m, p[j]);
        float sum = 0.0f;
        for (int j = 0; j < T; j++) {
            p[j] = p[j] == NEG_INF ? 0.0f : expf(p[j] - m);
            sum += p[j];
        }
        for (int j = 0; j < T; j++) p[j] /= sum;
    }
}

// `y_i = Σ_j p_ij v_j` per query head.
extern "C" __global__ void attend_values(const float* probs, const float* v, int seqs, int T, int heads, int kvh, int dim, float* y) {
    long n = (long)seqs * T * heads * dim;
    int group = heads / kvh;
    GRID_LOOP(n) {
        int e = idx % dim, h = (idx / dim) % heads;
        long ri = idx / ((long)dim * heads), s = ri / T;
        int i = ri % T;
        const float* p = probs + ((s * heads + h) * T + i) * T;
        float acc = 0.0f;
        for (int j = 0; j <= i; j++) acc += p[j] * v[((s * T + j) * kvh + h / group) * dim + e];
        y[idx] = acc;
    }
}

// Probability gradients `dy_i · v_j` where p_ij ≠ 0.
extern "C" __global__ void attend_dprob(const float* dy, const float* v, const float* probs, int seqs, int T, int heads, int kvh, int dim, float* dp) {
    long n = (long)seqs * heads * T * T;
    int group = heads / kvh;
    GRID_LOOP(n) {
        int j = idx % T, i = (idx / T) % T, h = (idx / ((long)T * T)) % heads;
        long s = idx / ((long)T * T * heads);
        float acc = 0.0f;
        if (probs[idx] != 0.0f) {
            const float* g = dy + ((s * T + i) * heads + h) * dim;
            const float* vv = v + ((s * T + j) * kvh + h / group) * dim;
            for (int e = 0; e < dim; e++) acc += g[e] * vv[e];
        }
        dp[idx] = acc;
    }
}

// Score gradients `p (dp − Σ p dp) · scale`, in place of `dp`.
extern "C" __global__ void softmax_backward_rows(const float* probs, float* dp, long rows, int T, float scale) {
    GRID_LOOP(rows) {
        const float* p = probs + idx * T;
        float* g = dp + idx * T;
        float mean = 0.0f;
        for (int j = 0; j < T; j++) mean += p[j] * g[j];
        for (int j = 0; j < T; j++) g[j] = p[j] * (g[j] - mean) * scale;
    }
}

// `dq_i = Σ_j ds_ij k_j` per query head.
extern "C" __global__ void attend_dq(const float* ds, const float* kr, int seqs, int T, int heads, int kvh, int dim, float* dq) {
    long n = (long)seqs * T * heads * dim;
    int group = heads / kvh;
    GRID_LOOP(n) {
        int e = idx % dim, h = (idx / dim) % heads;
        long ri = idx / ((long)dim * heads), s = ri / T;
        int i = ri % T;
        const float* g = ds + ((s * heads + h) * T + i) * T;
        float acc = 0.0f;
        for (int j = 0; j <= i; j++) acc += g[j] * kr[((s * T + j) * kvh + h / group) * dim + e];
        dq[idx] = acc;
    }
}

// `dk_j = Σ_h Σ_i ds_ij q_i` and `dv_j = Σ_h Σ_i p_ij dy_i` over the query
// heads of each key/value head.
extern "C" __global__ void attend_dkv(const float* ds, const float* probs, const float* qr, const float* dy, int seqs, int T, int heads, int kvh, int dim, float* dk, float* dv) {
    long n = (long)seqs * T * kvh * dim;
    int group = heads / kvh;
    GRID_LOOP(n) {
        int e = idx % dim, g = (idx / dim) % kvh;
        long rj = idx / ((long)dim * kvh), s = rj / T;
        int j = rj % T;
        float ak = 0.0f, av = 0.0f;
        for (int h = g * group; h < (g + 1) * group; h++) {
            for (int i = j; i < T; i++) {
                long at = ((s * heads + h) * T + i) * T + j;
                long qi = ((s * T + i) * heads + h) * dim + e;
                ak += ds[at] * qr[qi];
                av += probs[at] * dy[qi];
            }
        }
        dk[idx] = ak;
        dv[idx] = av;
    }
}
