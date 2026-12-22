// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet-2 mixer kernels of the backbone engine (FP32): the
// depthwise causal convolution along each token's visible chain, the gate
// and decay activations, and the state recurrence in its sequential form
// with its reverse-time adjoint. States are stored per token as
// `[row][head][K][V]`. One thread owns one value column of one head of one
// sequence through the whole recurrence, so the adjoint's accumulation into
// predecessor states needs no atomics; the sums over value columns are a
// separate pass, one thread per key channel.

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

// The recurrence, one thread per (sequence, head, value column):
// `S̄ = α ⊙ S_prev`, `r = S̄ᵀ(b ⊙ k)`, `S = S̄ + k (w v − r)ᵀ`, `o = Sᵀ q`.
extern "C" __global__ void recur_forward(const float* q, const float* k, const float* v, const float* erase, const float* write, const float* alpha, const int* pred, int seqs, int T, int H, int K, int V, float* states, float* out, float* r) {
    GRID_LOOP((long)seqs * H * V) {
        int j = idx % V, h = (idx / V) % H;
        long s = idx / ((long)V * H);
        for (int t = 0; t < T; t++) {
            long row = s * T + t, p = pred[row];
            long ko = (row * H + h) * K, vo = (row * H + h) * V + j;
            long base = ko * V + j, prev = p >= 0 ? (p * H + h) * K * V + j : -1;
            float rr = 0.0f;
            if (prev >= 0)
                for (int c = 0; c < K; c++) rr += alpha[ko + c] * states[prev + (long)c * V] * erase[ko + c] * k[ko + c];
            float wv = write[vo] * v[vo], o = 0.0f;
            for (int c = 0; c < K; c++) {
                float sb = prev >= 0 ? alpha[ko + c] * states[prev + (long)c * V] : 0.0f;
                float sn = sb + k[ko + c] * (wv - rr);
                states[base + (long)c * V] = sn;
                o += sn * q[ko + c];
            }
            out[vo] = o;
            r[vo] = rr;
        }
    }
}

// Reverse-time adjoint of recur_forward per (sequence, head, value column).
// `acc` starts at zero and ends holding each state's gradient; writes the
// gradient of `w v − r` per value (`dzr`) and the value and write-gate
// gradients.
extern "C" __global__ void recur_backward(const float* dout, const float* q, const float* k, const float* v, const float* erase, const float* write, const float* alpha, const int* pred, int seqs, int T, int H, int K, int V, float* acc, float* dzr, float* dwrite, float* dv) {
    GRID_LOOP((long)seqs * H * V) {
        int j = idx % V, h = (idx / V) % H;
        long s = idx / ((long)V * H);
        for (int t = T - 1; t >= 0; t--) {
            long row = s * T + t, p = pred[row];
            long ko = (row * H + h) * K, vo = (row * H + h) * V + j;
            long base = ko * V + j;
            float go = dout[vo], dz = 0.0f;
            for (int c = 0; c < K; c++) {
                float ds = acc[base + (long)c * V] + q[ko + c] * go;
                acc[base + (long)c * V] = ds;
                dz += ds * k[ko + c];
            }
            dzr[vo] = dz;
            dwrite[vo] = dz * v[vo];
            dv[vo] = dz * write[vo];
            if (p >= 0) {
                long prev = (p * H + h) * K * V + j;
                for (int c = 0; c < K; c++) {
                    float ds = acc[base + (long)c * V] - erase[ko + c] * k[ko + c] * dz;
                    acc[prev + (long)c * V] += alpha[ko + c] * ds;
                }
            }
        }
    }
}

// Gradients per (row, head, key channel), summed over value columns:
// q, k, the erase gate and the decay α.
extern "C" __global__ void recur_reduce(const float* dout, const float* k, const float* v, const float* erase, const float* write, const float* alpha, const int* pred, const float* states, const float* ds, const float* dzr, const float* r, int rows, int H, int K, int V, float* dq, float* dk, float* derase, float* dalpha) {
    GRID_LOOP((long)rows * H * K) {
        long rh = idx / K, row = rh / H, p = pred[row];
        int h = rh % H;
        long base = idx * V, vo = rh * V, prev = p >= 0 ? ((p * H + h) * K + idx % K) * V : -1;
        float a = alpha[idx], e = erase[idx] * k[idx];
        float gq = 0.0f, gk = 0.0f, de = 0.0f, da = 0.0f;
        for (int j = 0; j < V; j++) {
            gq += states[base + j] * dout[vo + j];
            gk += ds[base + j] * (write[vo + j] * v[vo + j] - r[vo + j]);
            if (prev >= 0) {
                float sp = states[prev + j];
                de -= a * sp * dzr[vo + j];
                da += (ds[base + j] - e * dzr[vo + j]) * sp;
            }
        }
        dq[idx] = gq;
        dk[idx] = gk + de * erase[idx];
        derase[idx] = de * k[idx];
        dalpha[idx] = da;
    }
}
