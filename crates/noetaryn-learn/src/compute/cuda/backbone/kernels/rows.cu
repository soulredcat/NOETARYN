// SPDX-License-Identifier: Apache-2.0
// Row kernels of the backbone engine (FP32): embedding gather and its
// adjoint, RMS and L2 normalization, Attention Residuals depth mixtures,
// elementwise gates, adaptive SwiGLU, exit gates and the multi-objective
// loss. Matches the f64 reference in crate::backbone. Each reduction has a
// fixed order; parameter gradients of row kernels are written per row and
// summed over rows by a matrix product, so no kernel uses atomics. The
// normalizations and the depth mixture run one warp per row, THREADS / 32
// rows per block, and take the row count last; the others one block per
// row.

#define THREADS 256
#define EPS 1e-6f
#define MAX_SOURCES 64
#define MAX_STEPS 16
#define NEG_INF __int_as_float(0xff800000)

__device__ float block_sum(float v) {
    __shared__ float s[THREADS];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int w = THREADS / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    float total = s[0];
    __syncthreads();
    return total;
}

__device__ float block_max(float v) {
    __shared__ float s[THREADS];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int w = THREADS / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + w]);
        __syncthreads();
    }
    float total = s[0];
    __syncthreads();
    return total;
}

__device__ float sigmoidf(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

// Sum over a warp in a fixed order.
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The row of this thread's warp in a warp-per-row kernel.
__device__ long warp_row() {
    return (long)blockIdx.x * (THREADS / 32) + threadIdx.x / 32;
}

// `out[r, :] = emb[tok[r], :]`.
extern "C" __global__ void gather_rows(const float* emb, const int* tok, long n, int d, float* out) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        out[i] = emb[(long)tok[i / d] * d + i % d];
}

// Adjoint of the gather: token `ids[u]` collects the rows
// `order[start[u]..start[u+1])` in that order.
extern "C" __global__ void scatter_rows(const float* drows, const int* order, const int* start, const int* ids, int distinct, int d, float* g) {
    long n = (long)distinct * d;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        int u = i / d, e = i % d;
        float acc = 0.0f;
        for (int k = start[u]; k < start[u + 1]; k++) acc += drows[(long)order[k] * d + e];
        g[(long)ids[u] * d + e] += acc;
    }
}

// `y = x / rms(x) · gain` (mean = 1) or `x / ‖x‖` (mean = 0); `gain` may
// be null. Keeps the inverse norm.
extern "C" __global__ void norm_forward(const float* x, const float* gain, int d, int mean, float* y, float* inv, long rows) {
    long row = warp_row();
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* xr = x + row * d;
    float acc = 0.0f;
    for (int i = lane; i < d; i += 32) acc += xr[i] * xr[i];
    float sum = warp_sum(acc);
    float k = 1.0f / sqrtf(sum / (mean ? (float)d : 1.0f) + EPS);
    if (lane == 0) inv[row] = k;
    for (int i = lane; i < d; i += 32) y[row * d + i] = xr[i] * k * (gain ? gain[i] : 1.0f);
}

// Adjoint of norm_forward: `dx (+)= inv·g∘dy − x·inv³·(g∘dy · x)/div`, and
// the gain gradient of each row into `dgain` (rows × d) when not null.
extern "C" __global__ void norm_backward(const float* dy, const float* x, const float* inv, const float* gain, int d, int mean, int accumulate, float* dx, float* dgain, long rows) {
    long row = warp_row(), base = row * d;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    float k0 = inv[row];
    float acc = 0.0f;
    for (int i = lane; i < d; i += 32) acc += dy[base + i] * (gain ? gain[i] : 1.0f) * x[base + i];
    float dot = warp_sum(acc);
    float k = k0 * k0 * k0 * dot / (mean ? (float)d : 1.0f);
    for (int i = lane; i < d; i += 32) {
        float v = k0 * dy[base + i] * (gain ? gain[i] : 1.0f) - x[base + i] * k;
        dx[base + i] = accumulate ? dx[base + i] + v : v;
        if (dgain) dgain[base + i] = dy[base + i] * x[base + i] * k0;
    }
}

// `h = Σ_i softmax_i(w · key_i) v_i` over `m` sources.
extern "C" __global__ void mix_forward(const float* const* vals, const float* const* keys, int m, const float* w, int d, float* h, float* alpha, long rows) {
    __shared__ float weights[THREADS / 32][MAX_SOURCES];
    long row = warp_row(), base = row * d;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    float* a = weights[threadIdx.x / 32];
    for (int s = 0; s < m; s++) {
        float acc = 0.0f;
        for (int i = lane; i < d; i += 32) acc += keys[s][base + i] * w[i];
        float dot = warp_sum(acc);
        if (lane == 0) a[s] = dot;
    }
    if (lane == 0) {
        float mx = a[0];
        for (int s = 1; s < m; s++) mx = fmaxf(mx, a[s]);
        float sum = 0.0f;
        for (int s = 0; s < m; s++) {
            a[s] = expf(a[s] - mx);
            sum += a[s];
        }
        for (int s = 0; s < m; s++) {
            a[s] /= sum;
            alpha[row * m + s] = a[s];
        }
    }
    __syncwarp();
    for (int i = lane; i < d; i += 32) {
        float acc = 0.0f;
        for (int s = 0; s < m; s++) acc += a[s] * vals[s][base + i];
        h[base + i] = acc;
    }
}

// Adjoint of mix_forward: adds into each source's value and key gradients
// and writes the row's pseudo-query gradient into `dw` (rows × d).
extern "C" __global__ void mix_backward(const float* dh, const float* w, const float* const* vals, const float* const* keys, const float* alpha, int m, int d, float* const* dvals, float* const* dkeys, float* dw) {
    __shared__ float ds[MAX_SOURCES];
    long base = (long)blockIdx.x * d;
    const float* a = alpha + (long)blockIdx.x * m;
    for (int s = 0; s < m; s++) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < d; i += THREADS) acc += dh[base + i] * vals[s][base + i];
        float dot = block_sum(acc);
        if (threadIdx.x == 0) ds[s] = dot;
    }
    if (threadIdx.x == 0) {
        float mean = 0.0f;
        for (int s = 0; s < m; s++) mean += a[s] * ds[s];
        for (int s = 0; s < m; s++) ds[s] = a[s] * (ds[s] - mean);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += THREADS) {
        float acc = 0.0f;
        for (int s = 0; s < m; s++) {
            acc += ds[s] * keys[s][base + i];
            dkeys[s][base + i] += ds[s] * w[i];
            dvals[s][base + i] += a[s] * dh[base + i];
        }
        dw[base + i] = acc;
    }
}

// `out = a + b (+ c)`; `c` may be null.
extern "C" __global__ void add3(const float* a, const float* b, const float* c, long n, float* out) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        out[i] = a[i] + b[i] + (c ? c[i] : 0.0f);
}

// `out += x`.
extern "C" __global__ void add_into(float* out, const float* x, long n) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) out[i] += x[i];
}

// Gates: `out = x · σ(z)` (kind 0) or `x · silu(z)` (kind 1).
extern "C" __global__ void gate_forward(const float* x, const float* z, long n, int kind, float* out) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float s = sigmoidf(z[i]);
        out[i] = x[i] * (kind ? z[i] * s : s);
    }
}

// Adjoint of gate_forward: overwrites `dx` and `dz`.
extern "C" __global__ void gate_backward(const float* dout, const float* x, const float* z, long n, int kind, float* dx, float* dz) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float s = sigmoidf(z[i]);
        float g = kind ? z[i] * s : s;
        float dg = kind ? s * (1.0f + z[i] * (1.0f - s)) : s * (1.0f - s);
        dx[i] = dout[i] * g;
        dz[i] = dout[i] * x[i] * dg;
    }
}

// Adaptive SwiGLU: `hidden = a σ(β a) · b` with β per column of `f`.
extern "C" __global__ void swiglu_forward(const float* gate, const float* up, const float* beta, int f, long n, float* hidden) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float a = gate[i];
        hidden[i] = a * sigmoidf(beta[i % f] * a) * up[i];
    }
}

// Adjoint of swiglu_forward; the β gradient of each element into `dbeta`.
extern "C" __global__ void swiglu_backward(const float* dh, const float* gate, const float* up, const float* beta, int f, long n, float* dgate, float* dup, float* dbeta) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float a = gate[i], b = up[i], be = beta[i % f];
        float s = sigmoidf(be * a);
        float dact = dh[i] * b;
        dup[i] = dh[i] * a * s;
        dgate[i] = dact * (s + be * a * s * (1.0f - s));
        dbeta[i] = dact * a * a * s * (1.0f - s);
    }
}

// One block per row: the exit gate `λ = σ(yk · w + b)`.
extern "C" __global__ void halt_forward(const float* yk, const float* w, const float* b, int d, float* lambda) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += THREADS) acc += yk[(long)blockIdx.x * d + i] * w[i];
    float dot = block_sum(acc);
    if (threadIdx.x == 0) lambda[blockIdx.x] = sigmoidf(dot + b[0]);
}

// Adjoint of halt_forward: the gate pre-activation gradient `dz` (rows)
// and `dyk = dz · w` (rows × d).
extern "C" __global__ void halt_backward(const float* dlambda, const float* lambda, const float* w, int rows, int d, float* dz, float* dyk) {
    long n = (long)rows * d;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        long r = i / d;
        float l = lambda[r];
        float g = dlambda[r] * l * (1.0f - l);
        if (i % d == 0) dz[r] = g;
        dyk[i] = g * w[i % d];
    }
}

// One block per row: the multi-objective loss of crate::backbone::objective
// over `steps` logits (steps × rows × vocab) and gates (steps × rows).
// Writes the row's value and exit-weighted loss into `loss` (rows × 2) and,
// with `grad`, replaces the logits by their gradients and writes the gate
// gradients. A negative target is ignored.
extern "C" __global__ void objective(float* logits, const float* lambda, const int* target, int rows, int vocab, int steps, float scale, float eta, float mu, int grad, float* dlambda, float* loss) {
    __shared__ float mx[MAX_STEPS], sm[MAX_STEPS], ce[MAX_STEPS], k[MAX_STEPS];
    int r = blockIdx.x, t = target[r];
    if (t < 0) {
        for (int j = 0; j < steps; j++) {
            for (int i = threadIdx.x; i < vocab; i += THREADS) logits[((long)j * rows + r) * vocab + i] = 0.0f;
            if (threadIdx.x == 0) dlambda[(long)j * rows + r] = 0.0f;
        }
        if (threadIdx.x == 0) loss[2 * r] = loss[2 * r + 1] = 0.0f;
        return;
    }
    for (int j = 0; j < steps; j++) {
        float* row = logits + ((long)j * rows + r) * vocab;
        float m = NEG_INF;
        for (int i = threadIdx.x; i < vocab; i += THREADS) m = fmaxf(m, row[i]);
        m = block_max(m);
        float acc = 0.0f;
        for (int i = threadIdx.x; i < vocab; i += THREADS) acc += expf(row[i] - m);
        float sum = block_sum(acc);
        if (threadIdx.x == 0) {
            mx[j] = m;
            sm[j] = sum;
            ce[j] = logf(sum) + m - row[t];
        }
    }
    if (threadIdx.x == 0) {
        double p[MAX_STEPS], rest = 1.0, nll = 0.0, ent = 0.0, all = 0.0;
        for (int j = 0; j < steps; j++) {
            double l = lambda[(long)j * rows + r];
            p[j] = j == steps - 1 ? rest : rest * l;
            rest *= 1.0 - l;
            nll += p[j] * ce[j];
            ent += p[j] * log(fmax(p[j], 1e-300));
            all += ce[j];
        }
        loss[2 * r] = (float)(scale * (nll + eta * ent + mu / steps * all));
        loss[2 * r + 1] = (float)nll;
        double dp[MAX_STEPS];
        for (int j = 0; j < steps; j++) {
            dp[j] = scale * (ce[j] + eta * (log(fmax(p[j], 1e-300)) + 1.0));
            k[j] = (float)(scale * (p[j] + mu / steps));
        }
        for (int q = 0; q < steps; q++) {
            double reach = 1.0, later = 0.0;
            for (int i = 0; i < q; i++) reach *= 1.0 - lambda[(long)i * rows + r];
            for (int j = q + 1; j < steps; j++) {
                double own = j + 1 == steps ? 1.0 : lambda[(long)j * rows + r], others = 1.0;
                for (int i = 0; i < j; i++)
                    if (i != q) others *= 1.0 - lambda[(long)i * rows + r];
                later += dp[j] * own * others;
            }
            dlambda[(long)q * rows + r] = q + 1 < steps ? (float)(dp[q] * reach - later) : 0.0f;
        }
    }
    __syncthreads();
    if (!grad) return;
    for (int j = 0; j < steps; j++) {
        float* row = logits + ((long)j * rows + r) * vocab;
        for (int i = threadIdx.x; i < vocab; i += THREADS) row[i] = (expf(row[i] - mx[j]) / sm[j] - (i == t ? 1.0f : 0.0f)) * k[j];
    }
}

// Inference: a row that exited before `step` repeats its exit step, so its
// sublayer input (rows × d) is the same sublayer's input in that step,
// held[exit[r]].
extern "C" __global__ void freeze_rows(float* hn, const float* const* held, const int* exit, int step, long n, int d) {
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        int e = exit[i / d];
        if (e >= 0 && e < step) hn[i] = held[e][i];
    }
}

// The exit rule after outer step `step`: an active row (exit −1) exits when
// its cumulative exit probability, recomputed in double from the gates
// (steps × rows), reaches `threshold`, or at the last step.
extern "C" __global__ void halt_update(const float* lambda, int* exit, int rows, int step, int steps, float threshold) {
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
        if (exit[r] >= 0) continue;
        double rest = 1.0, cumulative = 0.0;
        for (int j = 0; j <= step; j++) {
            double l = lambda[(long)j * rows + r];
            cumulative += j == steps - 1 ? rest : rest * l;
            rest *= 1.0 - l;
        }
        if (cumulative >= threshold || step == steps - 1) exit[r] = step;
    }
}

// One block per row: at the row's exit step, the NLL of its target (0 when
// negative) and the first arg max of its logits; and its exit margin, the
// smallest distance of the cumulative exit probability from the threshold
// over the steps before the last up to its exit. Writes rows × 3.
extern "C" __global__ void exit_readout(const float* logits, const float* lambda, const int* exit, const int* target, int rows, int vocab, int steps, float threshold, float* out) {
    int r = blockIdx.x, e = exit[r], t = target[r];
    const float* row = logits + ((long)e * rows + r) * vocab;
    float m = NEG_INF;
    for (int i = threadIdx.x; i < vocab; i += THREADS) m = fmaxf(m, row[i]);
    m = block_max(m);
    float acc = 0.0f, first = (float)vocab;
    for (int i = threadIdx.x; i < vocab; i += THREADS) {
        acc += expf(row[i] - m);
        if (row[i] == m) first = fminf(first, (float)i);
    }
    float sum = block_sum(acc);
    first = -block_max(-first);
    if (threadIdx.x == 0) {
        double rest = 1.0, cumulative = 0.0, margin = 1e300;
        for (int j = 0; j <= e && j < steps - 1; j++) {
            double l = lambda[(long)j * rows + r];
            cumulative += rest * l;
            rest *= 1.0 - l;
            margin = fmin(margin, fabs(cumulative - threshold));
        }
        out[3 * r] = t >= 0 ? logf(sum) + m - row[t] : 0.0f;
        out[3 * r + 1] = first;
        out[3 * r + 2] = (float)margin;
    }
}
