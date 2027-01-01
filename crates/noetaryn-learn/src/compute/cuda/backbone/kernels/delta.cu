// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet-2 mixer kernels of the backbone engine (FP32): the
// depthwise causal convolution along each token's visible chain, the gate
// and decay activations, and per-head group sums. The state recurrence is
// in chunk_forward.cu and chunk_adjoint.cu.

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

// Input gradient of conv_forward, one thread per row and channel:
// `dx[a,c] = Σ w[c,τ] dy[i,c]` over the rows `i` whose τ-th predecessor is
// `a`, listed in row order by `start` and `succ` (entries `i·taps + τ`).
extern "C" __global__ void conv_dx(const float* dy, const float* w, const int* start, const int* succ, int rows, int ch, int taps, float* dx) {
    GRID_LOOP((long)rows * ch) {
        int c = idx % ch;
        long at = idx / ch;
        float acc = 0.0f;
        for (int e = start[at]; e < start[at + 1]; e++) {
            int row = succ[e] / taps, tau = succ[e] % taps;
            acc += w[c * taps + tau] * dy[(long)row * ch + c];
        }
        dx[idx] = acc;
    }
}

#define CONV_ROWS 32

// Tap gradients of conv_forward in parts of CONV_ROWS rows of a sequence:
// the thread of channel `c` (blockIdx.x), tap `τ` and part `b` (blockIdx.y
// = b·taps + τ) of sequence `s` (blockIdx.z) writes
// `dw[((s·parts + b)·ch + c)·taps + τ] = Σ_i dy[i,c] x[a_τ(i),c]` over the
// part's rows in order. The column sum over the parts follows.
extern "C" __global__ void conv_dw(const float* dy, const float* x, const int* pred, int T, int ch, int taps, float* dw) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int tau = blockIdx.y % taps, b = blockIdx.y / taps, parts = gridDim.y / taps;
    const long s = blockIdx.z;
    const int end = min(T, (b + 1) * CONV_ROWS);
    float acc = 0.0f;
    for (int i = b * CONV_ROWS; i < end; i++) {
        long row = s * T + i, at = row;
        for (int k = 0; k < tau && at >= 0; k++) at = pred[at];
        if (at >= 0) acc += dy[row * ch + c] * x[at * ch + c];
    }
    dw[((s * parts + b) * ch + c) * taps + tau] = acc;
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
