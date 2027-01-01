// SPDX-License-Identifier: Apache-2.0
// The chunkwise Gated DeltaNet-2 recurrence (FP32), forward. Per head,
// `S̄ = Diag(α) S_prev`, `r = S̄ᵀ(b ⊙ k)`, `S = S̄ + k δᵀ` with the innovation
// `δ = w ⊙ v − r`, and `o = Sᵀ q`. Within a chunk the WY representation of
// the delta rule (Yang et al., NeurIPS 2024; Gated DeltaNet, ICLR 2025),
// restricted to chains, gives every innovation from one triangular solve,
// linear in the state S₀ the row's chain enters from:
//   (I + M) δ = U − P S₀,  M_ai = Σ_c b_ac k_ac k_ic e^{ℓ_ac − ℓ_ic} (i ⊏ a),
//   U = w ⊙ v, P_a = b_a ⊙ k_a ⊙ e^{ℓ_a}, so δ = Ũ − W̃ S₀ with T = (I + M)⁻¹,
//   Ũ = T U and W̃ = T P (T mixes only rows of one chain, which share S₀).
// Three kernels: chunk_prepare (every chunk at once) computes ℓ, T, the
// output coefficients A_ai = Σ_c q_ac k_ic e^{ℓ_ac − ℓ_ic} (i ⊑ a), Ũ, W̃ and
// the factors of the chunk's two output states; chunk_states runs the
// chunks of a sequence in order, per block of value columns, and passes
// only states between them; chunk_outputs (every chunk at once) forms
// `o_a = (q_a ⊙ e^{ℓ_a})ᵀ S₀ + Σ_{i ⊑ a} A_ai δ_i`.

// One block per chunk. Shared: ℓ, k and b ⊙ k ⊙ e^{ℓ} (CHUNK × K each), M
// and T. Writes ℓ, q ⊙ e^{ℓ}, b ⊙ k ⊙ e^{ℓ}, Ũ, W̃, T and A, and for the
// chunk's last row and latest branch row e the factors of their states,
// `S_e = Diag(e^{ℓ_e}) S₀ + Σ_{i ⊑ e} (k_i ⊙ e^{ℓ_e − ℓ_i}) δ_iᵀ`: the rows'
// `k_i ⊙ e^{ℓ_e − ℓ_i}` (zero off e's chain) and `e^{ℓ_e}`.
extern "C" __global__ void __launch_bounds__(CHUNK_THREADS) chunk_prepare(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ erase, const float* __restrict__ write, const float* __restrict__ alpha, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, float* __restrict__ lg, float* __restrict__ qg, float* __restrict__ bkg, float* __restrict__ ut, float* __restrict__ wt, float* __restrict__ tm, float* __restrict__ am, float* __restrict__ kl, float* __restrict__ kb, float* __restrict__ gl, float* __restrict__ gb) {
    __shared__ Tree tr;
    extern __shared__ float sh[];
    float *ls = sh, *ks = ls + CHUNK * K, *bs = ks + CHUNK * K, *M = bs + CHUNK * K, *Ts = M + CHUNK * CHUNK;
    int chunks = (T + CHUNK - 1) / CHUNK, tid = threadIdx.x, nt = blockDim.x;
    long blk = blockIdx.x;
    Span x = span(blk / chunks / H, blk / chunks % H, blk % chunks, T, H);
    chunk_tree(tr, pred, branch, x);
    int n = x.n, last = n - 1, br = tr.branch;
    // ℓ along the tree: a row's predecessor in the chunk precedes it.
    for (int c = tid; c < K; c += nt)
        for (int a = 0; a < n; a++) {
            long o = key_at(x, a, H, K) + c;
            float l = logf(__ldg(alpha + o));
            if (tr.up[a] >= 0) l += ls[tr.up[a] * K + c];
            ls[a * K + c] = l;
            ks[a * K + c] = __ldg(k + o);
            lg[o] = l;
        }
    __syncthreads();
    for (int p = tid; p < n * K; p += nt) {
        int a = p / K, c = p % K;
        long o = key_at(x, a, H, K) + c;
        float g = expf(ls[p]), kk = ks[p];
        bs[p] = __ldg(erase + o) * kk * g;
        qg[o] = __ldg(q + o) * g;
        bkg[o] = bs[p];
        kl[o] = on_chain(tr, last, a) ? kk * expf(ls[last * K + c] - ls[p]) : 0.0f;
        kb[o] = br >= 0 && on_chain(tr, br, a) ? kk * expf(ls[br * K + c] - ls[p]) : 0.0f;
    }
    for (int c = tid; c < K; c += nt) {
        gl[x.at * K + c] = expf(ls[last * K + c]);
        gb[x.at * K + c] = br >= 0 ? expf(ls[br * K + c]) : 0.0f;
    }
    for (int p = tid; p < CHUNK * CHUNK; p += nt) {
        int a = p / CHUNK, i = p % CHUNK;
        float m = 0.0f, s = 0.0f;
        if (a < n && on_chain(tr, a, i)) {
            long oa = key_at(x, a, H, K);
            for (int c = 0; c < K; c++) {
                float kr = ks[i * K + c] * expf(ls[a * K + c] - ls[i * K + c]);
                s += __ldg(q + oa + c) * kr;
                if (i < a) m += __ldg(erase + oa + c) * ks[a * K + c] * kr;
            }
        }
        M[p] = m;
        am[x.at * CHUNK * CHUNK + p] = s;
    }
    __syncthreads();
    // T = (I + M)⁻¹ row by row: T_ai = [a = i] − Σ_{i ⊑ m ⊏ a} M_am T_mi.
    if (tid < 32) {
        for (int a = 0; a < CHUNK; a++) {
            if (tid < CHUNK) {
                int i = tid;
                float t = i == a && a < n ? 1.0f : 0.0f;
                if (a < n && i < a && on_chain(tr, a, i))
                    for (int m = i; m < a; m++)
                        if (on_chain(tr, a, m)) t -= M[a * CHUNK + m] * Ts[m * CHUNK + i];
                Ts[a * CHUNK + i] = t;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (int p = tid; p < CHUNK * CHUNK; p += nt) tm[x.at * CHUNK * CHUNK + p] = Ts[p];
    for (int p = tid; p < n * V; p += nt) {
        int a = p / V, j = p % V;
        float s = 0.0f;
        for (int i = 0; i <= a; i++)
            if (on_chain(tr, a, i)) {
                long o = value_at(x, i, H, V) + j;
                s += Ts[a * CHUNK + i] * (__ldg(write + o) * __ldg(v + o));
            }
        ut[value_at(x, a, H, V) + j] = s;
    }
    for (int p = tid; p < n * K; p += nt) {
        int a = p / K, c = p % K;
        float s = 0.0f;
        for (int i = 0; i <= a; i++)
            if (on_chain(tr, a, i)) s += Ts[a * CHUNK + i] * bs[i * K + c];
        wt[key_at(x, a, H, K) + c] = s;
    }
}

// One block per sequence, head and block of COLS value columns; the chunks
// of the sequence in order. Shared: the state of the row before the chunk
// and the branch state (K × COLS each), W̃ and the two end factors (CHUNK ×
// K each), the chunk's innovations and the end decays. Writes every
// innovation and each chunk's two entry states.
extern "C" __global__ void __launch_bounds__(CHUNK_THREADS) chunk_states(const float* __restrict__ ut, const float* __restrict__ wt, const float* __restrict__ kl, const float* __restrict__ kb, const float* __restrict__ gl, const float* __restrict__ gb, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, float* __restrict__ delta, float* __restrict__ entries) {
    __shared__ Tree tr;
    extern __shared__ float sh[];
    float *Sp = sh, *Sb = Sp + K * COLS, *W = Sb + K * COLS, *L = W + CHUNK * K, *B = L + CHUNK * K, *D = B + CHUNK * K, *gls = D + CHUNK * COLS, *gbs = gls + K;
    int chunks = (T + CHUNK - 1) / CHUNK, blocks = (V + COLS - 1) / COLS, tid = threadIdx.x, nt = blockDim.x;
    long blk = blockIdx.x;
    int j0 = blk % blocks * COLS, cols = min(COLS, V - j0), h = blk / blocks % H;
    long s = blk / blocks / H;
    for (int p = tid; p < K * COLS; p += nt) Sp[p] = Sb[p] = 0.0f;
    for (int chunk = 0; chunk < chunks; chunk++) {
        Span x = span(s, h, chunk, T, H);
        chunk_tree(tr, pred, branch, x);
        int n = x.n, last = n - 1, br = tr.branch;
        long KV = (long)K * V, e0 = 2 * x.at * KV;
        for (int p = tid; p < K * COLS; p += nt) {
            int c = p / COLS, jj = p % COLS;
            if (jj < cols) {
                entries[e0 + c * V + j0 + jj] = Sp[p];
                entries[e0 + KV + c * V + j0 + jj] = Sb[p];
            }
        }
        for (int p = tid; p < n * K; p += nt) {
            long o = key_at(x, p / K, H, K) + p % K;
            W[p] = wt[o];
            L[p] = kl[o];
            B[p] = kb[o];
        }
        for (int c = tid; c < K; c += nt) {
            gls[c] = gl[x.at * K + c];
            gbs[c] = gb[x.at * K + c];
        }
        __syncthreads();
        // δ = Ũ − W̃ S₀(root).
        for (int p = tid; p < CHUNK * COLS; p += nt) {
            int a = p / COLS, jj = p % COLS;
            float d = 0.0f;
            if (a < n && jj < cols) {
                d = ut[value_at(x, a, H, V) + j0 + jj];
                int root = tr.root[a];
                if (root != ZERO)
                    for (int c = 0; c < K; c++) d -= W[a * K + c] * entry(root, Sp, Sb, c * COLS + jj);
                delta[value_at(x, a, H, V) + j0 + jj] = d;
            }
            D[p] = d;
        }
        __syncthreads();
        // The states of the last row and of the latest branch row.
        float nl[PER], nb[PER];
#pragma unroll
        for (int e = 0; e < PER; e++) {
            int p = tid + e * nt, c = p / COLS;
            nl[e] = nb[e] = 0.0f;
            if (p >= K * COLS) continue;
            float y = gls[c] * entry(tr.root[last], Sp, Sb, p);
            for (int i = 0; i < n; i++) y += L[i * K + c] * D[i * COLS + p % COLS];
            nl[e] = y;
            if (br >= 0) {
                y = gbs[c] * entry(tr.root[br], Sp, Sb, p);
                for (int i = 0; i < n; i++) y += B[i * K + c] * D[i * COLS + p % COLS];
                nb[e] = y;
            }
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < PER; e++) {
            int p = tid + e * nt;
            if (p >= K * COLS) continue;
            Sp[p] = nl[e];
            if (br >= 0) Sb[p] = nb[e];
        }
    }
}

// One block per chunk; each thread a value column and half of the rows.
// Shared: q ⊙ e^{ℓ} (CHUNK × K) and A.
extern "C" __global__ void __launch_bounds__(CHUNK_THREADS) chunk_outputs(const float* __restrict__ qg, const float* __restrict__ am, const float* __restrict__ delta, const float* __restrict__ entries, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, float* __restrict__ out) {
    __shared__ Tree tr;
    extern __shared__ float sh[];
    float *Q = sh, *A = Q + CHUNK * K;
    int chunks = (T + CHUNK - 1) / CHUNK, tid = threadIdx.x, nt = blockDim.x;
    long blk = blockIdx.x;
    Span x = span(blk / chunks / H, blk / chunks % H, blk % chunks, T, H);
    chunk_tree(tr, pred, branch, x);
    int n = x.n;
    for (int p = tid; p < n * K; p += nt) Q[p] = qg[key_at(x, p / K, H, K) + p % K];
    for (int p = tid; p < CHUNK * CHUNK; p += nt) A[p] = am[x.at * CHUNK * CHUNK + p];
    __syncthreads();
    const int half = CHUNK / 2;
    long KV = (long)K * V;
    const float *sp = entries + 2 * x.at * KV, *sb = sp + KV;
    for (int p = tid; p < 2 * V; p += nt) {
        int j = p % V, a0 = p / V * half;
        float o[half];
#pragma unroll
        for (int r = 0; r < half; r++) o[r] = 0.0f;
        for (int c = 0; c < K; c++) {
            float s0p = sp[c * V + j], s0b = sb[c * V + j];
#pragma unroll
            for (int r = 0; r < half; r++) {
                int root = tr.root[a0 + r];
                o[r] += Q[(a0 + r) * K + c] * (root == PREV ? s0p : (root == BRANCH ? s0b : 0.0f));
            }
        }
#pragma unroll
        for (int r = 0; r < half; r++) {
            int a = a0 + r;
            if (a >= n) continue;
            for (int i = 0; i <= a; i++)
                if (on_chain(tr, a, i)) o[r] += A[a * CHUNK + i] * delta[value_at(x, i, H, V) + j];
            out[value_at(x, a, H, V) + j] = o[r];
        }
    }
}
