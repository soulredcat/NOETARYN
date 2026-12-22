// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet-2 mixer kernels of the backbone engine (FP32): the
// depthwise causal convolution along each token's visible chain, the gate
// and decay activations, and per-head group sums. The state recurrence is
// in scan.cu.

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
