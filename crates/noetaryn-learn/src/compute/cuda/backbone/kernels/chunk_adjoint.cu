// SPDX-License-Identifier: Apache-2.0
// The adjoint of the chunkwise recurrence (chunk_forward.cu), as
// chunk_adjoint in crate::backbone's chunked.rs derives it, after
// chunk_prepare has recomputed its coefficients. Each chunk maps its two
// entry states (of the row before it and the branch state) to its outputs
// and its two output states (of its last row and of its latest branch row),
// linearly. chunk_adjoint_states runs the chunks of a sequence in reverse,
// per block of value columns, with the gradients of the two output states:
//   g_i = Σ_{t ⊒ i} A_ti do_t + Σ_e (k_i ⊙ e^{ℓ_e − ℓ_i})ᵀ dS_e,
//   dr = (I + M)⁻ᵀ g = Tᵀ g (the innovations' gradient, which gives those of
//   w and v), and the entry states' gradients
//   dS₀ = Σ_a e^{ℓ_a} ⊙ (q_a do_aᵀ − b_a ⊙ k_a dr_aᵀ) + Σ_e e^{ℓ_e} ⊙ dS_e
//   over the rows and ends whose chain enters from that state, the branch
//   state's gradient passing through a chunk without a branch row.
// chunk_adjoint then forms every gradient per key channel in each chunk at
// once: of q, k, the erase gate and α, the last through ℓ down the tree.

// One block per sequence, head and block of COLS value columns. Shared:
// the two state gradients (K × COLS each); the end factors, q ⊙ e^{ℓ} and
// b ⊙ k ⊙ e^{ℓ} (CHUNK × K each); A and T; the chunk's output gradients, g
// and dr (CHUNK × COLS each); the end decays. Writes dr, the gradients of
// w and v, and each chunk's two output-state gradients.
extern "C" __global__ void __launch_bounds__(CHUNK_THREADS) chunk_adjoint_states(const float* __restrict__ dout, const float* __restrict__ v, const float* __restrict__ write, const float* __restrict__ qg, const float* __restrict__ bkg, const float* __restrict__ tm, const float* __restrict__ am, const float* __restrict__ kl, const float* __restrict__ kb, const float* __restrict__ gl, const float* __restrict__ gb, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, float* __restrict__ dr, float* __restrict__ dends, float* __restrict__ dwrite, float* __restrict__ dv) {
    __shared__ Tree tr;
    extern __shared__ float sh[];
    float *dP = sh, *dB = dP + K * COLS, *L = dB + K * COLS, *B = L + CHUNK * K, *Q = B + CHUNK * K, *Bk = Q + CHUNK * K;
    float *A = Bk + CHUNK * K, *Tm = A + CHUNK * CHUNK, *Do = Tm + CHUNK * CHUNK, *G = Do + CHUNK * COLS, *R = G + CHUNK * COLS, *gls = R + CHUNK * COLS, *gbs = gls + K;
    int chunks = (T + CHUNK - 1) / CHUNK, blocks = (V + COLS - 1) / COLS, tid = threadIdx.x, nt = blockDim.x;
    long blk = blockIdx.x;
    int j0 = blk % blocks * COLS, cols = min(COLS, V - j0), h = blk / blocks % H;
    long s = blk / blocks / H;
    for (int p = tid; p < K * COLS; p += nt) dP[p] = dB[p] = 0.0f;
    for (int chunk = chunks - 1; chunk >= 0; chunk--) {
        Span x = span(s, h, chunk, T, H);
        chunk_tree(tr, pred, branch, x);
        int n = x.n, last = n - 1, br = tr.branch;
        long KV = (long)K * V, e0 = 2 * x.at * KV;
        for (int p = tid; p < K * COLS; p += nt) {
            int c = p / COLS, jj = p % COLS;
            if (jj < cols) {
                dends[e0 + c * V + j0 + jj] = dP[p];
                dends[e0 + KV + c * V + j0 + jj] = br >= 0 ? dB[p] : 0.0f;
            }
        }
        for (int p = tid; p < n * K; p += nt) {
            long o = key_at(x, p / K, H, K) + p % K;
            L[p] = kl[o];
            B[p] = kb[o];
            Q[p] = qg[o];
            Bk[p] = bkg[o];
        }
        for (int p = tid; p < CHUNK * CHUNK; p += nt) {
            A[p] = am[x.at * CHUNK * CHUNK + p];
            Tm[p] = tm[x.at * CHUNK * CHUNK + p];
        }
        for (int p = tid; p < CHUNK * COLS; p += nt) {
            int a = p / COLS, jj = p % COLS;
            Do[p] = a < n && jj < cols ? dout[value_at(x, a, H, V) + j0 + jj] : 0.0f;
        }
        for (int c = tid; c < K; c += nt) {
            gls[c] = gl[x.at * K + c];
            gbs[c] = gb[x.at * K + c];
        }
        __syncthreads();
        for (int p = tid; p < CHUNK * COLS; p += nt) {
            int i = p / COLS, jj = p % COLS;
            float g = 0.0f;
            if (i < n) {
                for (int t = i; t < n; t++)
                    if (on_chain(tr, t, i)) g += A[t * CHUNK + i] * Do[t * COLS + jj];
                for (int c = 0; c < K; c++) g += L[i * K + c] * dP[c * COLS + jj];
                if (br >= 0)
                    for (int c = 0; c < K; c++) g += B[i * K + c] * dB[c * COLS + jj];
            }
            G[p] = g;
        }
        __syncthreads();
        for (int p = tid; p < CHUNK * COLS; p += nt) {
            int i = p / COLS, jj = p % COLS;
            float d = 0.0f;
            for (int t = i; t < n; t++)
                if (on_chain(tr, t, i)) d += Tm[t * CHUNK + i] * G[t * COLS + jj];
            R[p] = d;
            if (i < n && jj < cols) {
                long o = value_at(x, i, H, V) + j0 + jj;
                dr[o] = d;
                dwrite[o] = d * __ldg(v + o);
                dv[o] = d * __ldg(write + o);
            }
        }
        __syncthreads();
        float np[PER], nb[PER];
#pragma unroll
        for (int e = 0; e < PER; e++) {
            int p = tid + e * nt, c = p / COLS, jj = p % COLS;
            np[e] = nb[e] = 0.0f;
            if (p >= K * COLS) continue;
            float gp = 0.0f, gb = 0.0f;
            for (int a = 0; a < n; a++) {
                float t = Q[a * K + c] * Do[a * COLS + jj] - Bk[a * K + c] * R[a * COLS + jj];
                gp += tr.root[a] == PREV ? t : 0.0f;
                gb += tr.root[a] == BRANCH ? t : 0.0f;
            }
            float t = gls[c] * dP[p];
            gp += tr.root[last] == PREV ? t : 0.0f;
            gb += tr.root[last] == BRANCH ? t : 0.0f;
            t = br >= 0 ? gbs[c] * dB[p] : dB[p];
            gp += br >= 0 && tr.root[br] == PREV ? t : 0.0f;
            gb += br < 0 || tr.root[br] == BRANCH ? t : 0.0f;
            np[e] = gp;
            nb[e] = gb;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < PER; e++) {
            int p = tid + e * nt;
            if (p >= K * COLS) continue;
            dP[p] = np[e];
            dB[p] = nb[e];
        }
    }
}

// One block per chunk, one thread per key channel. Shared, first: the two
// entry states and the two output-state gradients (K × (TILE + 1) each,
// padded against bank conflicts) and the chunk's output gradients, dr and
// innovations (CHUNK × TILE each), tile by tile over the value columns;
// then q, k, the erase gate and ℓ (CHUNK × K each) in the same space; the
// pair coefficients' gradients dM and dA throughout. Each thread's sums
// over value columns stay in registers.
extern "C" __global__ void __launch_bounds__(CHUNK_THREADS) chunk_adjoint(const float* __restrict__ dout, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ erase, const float* __restrict__ alpha, const float* __restrict__ lg, const float* __restrict__ delta, const float* __restrict__ dr, const float* __restrict__ entries, const float* __restrict__ dends, const int* __restrict__ pred, const int* __restrict__ branch, int T, int H, int K, int V, float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ derase, float* __restrict__ dalpha) {
    __shared__ Tree tr;
    __shared__ float dm[CHUNK * CHUNK], da[CHUNK * CHUNK];
    extern __shared__ float sh[];
    const int W = TILE + 1;
    float *Sp = sh, *Sb = Sp + K * W, *El = Sb + K * W, *Eb = El + K * W, *Do = Eb + K * W, *R = Do + CHUNK * TILE, *D = R + CHUNK * TILE;
    int chunks = (T + CHUNK - 1) / CHUNK, tid = threadIdx.x, nt = blockDim.x, c = tid;
    long blk = blockIdx.x;
    Span x = span(blk / chunks / H, blk / chunks % H, blk % chunks, T, H);
    chunk_tree(tr, pred, branch, x);
    int n = x.n, last = n - 1, br = tr.branch;
    long KV = (long)K * V, e0 = 2 * x.at * KV;
    float eq[CHUNK], er[CHUNK], el[CHUNK], eb[CHUNK], sl = 0.0f, sb = 0.0f, pm[PAIRS], pa[PAIRS];
#pragma unroll
    for (int a = 0; a < CHUNK; a++) eq[a] = er[a] = el[a] = eb[a] = 0.0f;
#pragma unroll
    for (int e = 0; e < PAIRS; e++) pm[e] = pa[e] = 0.0f;
    for (int j0 = 0; j0 < V; j0 += TILE) {
        int w = min(TILE, V - j0);
        __syncthreads();
        for (int p = tid; p < K * TILE; p += nt) {
            int ch = p / TILE, jj = p % TILE;
            long o = ch * V + j0 + jj;
            bool in = jj < w;
            Sp[ch * W + jj] = in ? entries[e0 + o] : 0.0f;
            Sb[ch * W + jj] = in ? entries[e0 + KV + o] : 0.0f;
            El[ch * W + jj] = in ? dends[e0 + o] : 0.0f;
            Eb[ch * W + jj] = in ? dends[e0 + KV + o] : 0.0f;
        }
        for (int p = tid; p < CHUNK * TILE; p += nt) {
            int a = p / TILE, jj = p % TILE;
            bool in = a < n && jj < w;
            long o = value_at(x, a, H, V) + j0 + jj;
            Do[p] = in ? dout[o] : 0.0f;
            R[p] = in ? dr[o] : 0.0f;
            D[p] = in ? delta[o] : 0.0f;
        }
        __syncthreads();
        if (c < K)
            for (int jj = 0; jj < TILE; jj++) {
                float sp = Sp[c * W + jj], s0b = Sb[c * W + jj], dsl = El[c * W + jj], dsb = Eb[c * W + jj];
#pragma unroll
                for (int a = 0; a < CHUNK; a++) {
                    int root = tr.root[a];
                    float s0 = root == PREV ? sp : (root == BRANCH ? s0b : 0.0f);
                    eq[a] += Do[a * TILE + jj] * s0;
                    er[a] += R[a * TILE + jj] * s0;
                    el[a] += D[a * TILE + jj] * dsl;
                    eb[a] += D[a * TILE + jj] * dsb;
                }
                sl += dsl * (tr.root[last] == PREV ? sp : (tr.root[last] == BRANCH ? s0b : 0.0f));
                if (br >= 0) sb += dsb * (tr.root[br] == PREV ? sp : (tr.root[br] == BRANCH ? s0b : 0.0f));
            }
#pragma unroll
        for (int e = 0; e < PAIRS; e++) {
            int p = tid + e * CHUNK_THREADS, a = p / CHUNK, i = p % CHUNK;
            for (int jj = 0; jj < TILE; jj++) {
                pm[e] -= R[a * TILE + jj] * D[i * TILE + jj];
                pa[e] += Do[a * TILE + jj] * D[i * TILE + jj];
            }
        }
    }
#pragma unroll
    for (int e = 0; e < PAIRS; e++) {
        dm[tid + e * CHUNK_THREADS] = pm[e];
        da[tid + e * CHUNK_THREADS] = pa[e];
    }
    __syncthreads();
    float *Qs = sh, *Ks = Qs + CHUNK * K, *Bs = Ks + CHUNK * K, *Ls = Bs + CHUNK * K;
    for (int p = tid; p < n * K; p += nt) {
        long o = key_at(x, p / K, H, K) + p % K;
        Qs[p] = __ldg(q + o);
        Ks[p] = __ldg(k + o);
        Bs[p] = __ldg(erase + o);
        Ls[p] = lg[o];
    }
    __syncthreads();
    if (c >= K) return;
    float gk[CHUNK], gl[CHUNK], to_last = 0.0f, to_branch = 0.0f;
#pragma unroll
    for (int a = 0; a < CHUNK; a++) gk[a] = gl[a] = 0.0f;
#pragma unroll
    for (int a = 0; a < CHUNK; a++) {
        if (a >= n) continue;
        float qa = Qs[a * K + c], ka = Ks[a * K + c], ba = Bs[a * K + c], la = Ls[a * K + c], g = expf(la);
        // Through the entry state: o's term q_a ⊙ e^{ℓ_a} and r's b_a ⊙ k_a ⊙ e^{ℓ_a}.
        float gq = eq[a] * g, de = -er[a], ge = de * ka * g;
        gk[a] += de * ba * g;
        gl[a] += (eq[a] * qa + de * ba * ka) * g;
        // The output states carry k_a ⊙ e^{ℓ_e − ℓ_a} δ_a.
        if (on_chain(tr, last, a)) {
            float t = el[a] * expf(Ls[last * K + c] - la);
            gk[a] += t;
            to_last += t * ka;
            gl[a] -= t * ka;
        }
        if (br >= 0 && on_chain(tr, br, a)) {
            float t = eb[a] * expf(Ls[br * K + c] - la);
            gk[a] += t;
            to_branch += t * ka;
            gl[a] -= t * ka;
        }
        // The coefficients of row a on its chain: M (i ⊏ a) and A (i ⊑ a).
#pragma unroll
        for (int i = 0; i <= a; i++) {
            if (!on_chain(tr, a, i)) continue;
            float gm = i < a ? dm[a * CHUNK + i] : 0.0f, ga = da[a * CHUNK + i];
            float ki = Ks[i * K + c], r = expf(la - Ls[i * K + c]);
            float t = gm * ba * ka * ki * r + ga * qa * ki * r;
            ge += gm * ka * ki * r;
            gk[a] += gm * ba * ki * r;
            gk[i] += gm * ba * ka * r + ga * qa * r;
            gq += ga * ki * r;
            gl[a] += t;
            gl[i] -= t;
        }
        long o = key_at(x, a, H, K) + c;
        dq[o] = gq;
        derase[o] = ge;
    }
    to_last += expf(Ls[last * K + c]) * sl;
    if (br >= 0) to_branch += expf(Ls[br * K + c]) * sb;
#pragma unroll
    for (int a = 0; a < CHUNK; a++) {
        if (a == last) gl[a] += to_last;
        if (a == br) gl[a] += to_branch;
    }
    // ℓ_t sums ln α_a over a ⊑ t: α_a's gradient gathers those of ℓ_t, t ⊒ a.
#pragma unroll
    for (int a = 0; a < CHUNK; a++) {
        if (a >= n) continue;
        float sum = 0.0f;
#pragma unroll
        for (int t = a; t < CHUNK; t++)
            if (on_chain(tr, t, a)) sum += gl[t];
        long o = key_at(x, a, H, K) + c;
        dk[o] = gk[a];
        dalpha[o] = sum / __ldg(alpha + o);
    }
}
