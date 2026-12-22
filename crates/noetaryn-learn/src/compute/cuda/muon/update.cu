// SPDX-License-Identifier: Apache-2.0
// Kernels of the Muon/AdamW hybrid update (FP32 values, FP64 norms).
// Every reduction has one fixed order, so the update is reproducible.

#define THREADS 256

__device__ double block_sum(double v) {
    __shared__ double s[THREADS];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int w = THREADS / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    double total = s[0];
    __syncthreads();
    return total;
}

// Partial sums of squares of `x[0..n)`, one block per chunk of `chunk` elements.
extern "C" __global__ void sumsq_partial(const float* x, long n, long chunk, double* partial) {
    long start = (long)blockIdx.x * chunk;
    long end = min(start + chunk, n);
    double acc = 0.0;
    for (long i = start + threadIdx.x; i < end; i += THREADS) {
        double v = x[i];
        acc += v * v;
    }
    double total = block_sum(acc);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

// `out[0] = Σ partial[0..count)` in one block.
extern "C" __global__ void sum_final(const double* partial, int count, double* out) {
    double acc = 0.0;
    for (int i = threadIdx.x; i < count; i += THREADS) acc += partial[i];
    double total = block_sum(acc);
    if (threadIdx.x == 0) out[0] = total;
}

// The global-norm clip factor from the gradient's sum of squares.
extern "C" __global__ void clip_factor(const double* sumsq, float clip, float* factor) {
    double norm = sqrt(sumsq[0]);
    factor[0] = norm > (double)clip ? (float)((double)clip / norm) : 1.0f;
}

// Muon momentum `m ← μm + g·f` and the Nesterov direction `u = g·f + μm`.
extern "C" __global__ void muon_momentum(const float* g, float* m, float* u, long n, const float* factor, float mu) {
    float f = factor[0];
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) {
        float gi = g[i] * f;
        float next = mu * m[i] + gi;
        m[i] = next;
        u[i] = gi + mu * next;
    }
}

// `x ← x / (‖x‖ + 1e-7)` from the sum of squares of `x`.
extern "C" __global__ void divide_by_norm(float* x, long n, const double* sumsq) {
    float inv = (float)(1.0 / (sqrt(sumsq[0]) + 1e-7));
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) x[i] *= inv;
}

// `dst[c·rows + r] = src[r·cols + c]`.
extern "C" __global__ void transpose(const float* src, int rows, int cols, float* dst) {
    long n = (long)rows * cols;
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) {
        long r = i / cols, c = i % cols;
        dst[c * rows + r] = src[i];
    }
}

// `out = b·gram + c·square`.
extern "C" __global__ void quintic_poly(const float* gram, const float* square, long n, float b, float c, float* out) {
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) out[i] = b * gram[i] + c * square[i];
}

// `x ← a·x + y`.
extern "C" __global__ void scale_add(float* x, const float* y, long n, float a) {
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) x[i] = a * x[i] + y[i];
}

// Muon step `p ← p − lr·(scale·o + wd·p)`.
extern "C" __global__ void muon_apply(float* p, const float* o, long n, float lr, float scale, float wd) {
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) {
        float w = p[i];
        p[i] = w - lr * (scale * o[i] + wd * w);
    }
}

// AdamW step with bias corrections `bc1`, `bc2` and decoupled decay `wd`.
extern "C" __global__ void adamw_apply(float* p, const float* g, float* m, float* v, long n, const float* factor, float lr, float b1, float b2, float bc1, float bc2, float eps, float wd) {
    float f = factor[0];
    for (long i = blockIdx.x * (long)THREADS + threadIdx.x; i < n; i += (long)gridDim.x * THREADS) {
        float gi = g[i] * f;
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float w = p[i];
        p[i] = w - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * w);
    }
}
