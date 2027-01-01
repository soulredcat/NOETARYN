// SPDX-License-Identifier: Apache-2.0
// Shared by the chunkwise recurrence's kernels (chunk_forward.cu,
// chunk_adjoint.cu), the device form of crate::backbone's chunked.rs.
//
// A chunk is a run of CHUNK rows of one sequence (the last may be
// shorter). Within it the rows form a tree: a row's predecessor lies in the
// chunk or before it, where its chain enters from no state (ZERO), from the
// state of the row before the chunk (PREV) or from the branch state, that of
// the latest branch row before the chunk (BRANCH). ℓ, the log-decay summed
// along a chain from where it enters the chunk, makes every decay ratio
// e^{ℓ_t − ℓ_i} of rows i ⊑ t a product of decays along the chain, at most 1.
//
// Layouts: key-wide arrays `[row][head][K]`, value-wide arrays
// `[row][head][V]` (row = sequence · T + t); per chunk (`(sequence · H +
// head) · chunks + chunk`) the matrices `[CHUNK][CHUNK]`, the vectors `[K]`
// and the two states (row before the chunk, branch state) `[2][K][V]`.
// Every sum has a fixed order and no kernel uses atomics, so results repeat
// bit for bit.

#define CHUNK 16
#define CHUNK_THREADS 128
// Value columns per block of the sequential kernels, and per tile of the
// adjoint's sums over value columns.
#define COLS 8
#define TILE 8
// Key channels per head, at most (one thread per channel in chunk_adjoint).
#define MAX_KEY 128
// Entries of a K × COLS state block per thread, at most, and pairs of rows
// of a chunk per thread.
#define PER (MAX_KEY * COLS / CHUNK_THREADS)
#define PAIRS (CHUNK * CHUNK / CHUNK_THREADS)

#define ZERO 0
#define PREV 1
#define BRANCH 2

struct Tree {
    // Predecessor within the chunk (−1: before it or none), the entry of
    // the row's chain, and the rows on its chain (bit i: i ⊑ a).
    int up[CHUNK];
    int root[CHUNK];
    unsigned on[CHUNK];
    // The chunk's latest branch row (−1: none).
    int branch;
};

// A chunk's place: sequence, head, chunk, its first row and its rows.
struct Span {
    long s, row0, at;
    int h, chunk, n;
};

__device__ Span span(long s, int h, int chunk, int T, int H) {
    int chunks = (T + CHUNK - 1) / CHUNK;
    Span x;
    x.s = s;
    x.h = h;
    x.chunk = chunk;
    x.n = min(CHUNK, T - chunk * CHUNK);
    x.row0 = s * T + (long)chunk * CHUNK;
    x.at = ((long)s * H + h) * chunks + chunk;
    return x;
}

// Offsets of local row `a`'s key and value entries.
__device__ long key_at(const Span& x, int a, int H, int K) {
    return ((x.row0 + a) * H + x.h) * (long)K;
}

__device__ long value_at(const Span& x, int a, int H, int V) {
    return ((x.row0 + a) * H + x.h) * (long)V;
}

__device__ bool on_chain(const Tree& tr, int a, int i) {
    return (tr.on[a] >> i) & 1u;
}

// Builds the chunk's tree from the predecessors (global rows, −1: none) and
// the branch flags; every thread of the block calls it.
__device__ void chunk_tree(Tree& tr, const int* __restrict__ pred, const int* __restrict__ branch, const Span& x) {
    __syncthreads();
    if (threadIdx.x == 0) {
        tr.branch = -1;
        for (int a = 0; a < CHUNK; a++) {
            if (a >= x.n) {
                tr.up[a] = -1;
                tr.root[a] = ZERO;
                tr.on[a] = 0u;
                continue;
            }
            long p = __ldg(pred + x.row0 + a);
            int u = p >= x.row0 ? (int)(p - x.row0) : -1;
            tr.up[a] = u;
            tr.root[a] = u >= 0 ? tr.root[u] : (p < 0 ? ZERO : (p == x.row0 - 1 ? PREV : BRANCH));
            tr.on[a] = (1u << a) | (u >= 0 ? tr.on[u] : 0u);
            if (__ldg(branch + x.row0 + a)) tr.branch = a;
        }
    }
    __syncthreads();
}

// The entry state of a chain rooted at `root`, at `i` of a state block.
__device__ float entry(int root, const float* sp, const float* sb, long i) {
    return root == PREV ? sp[i] : (root == BRANCH ? sb[i] : 0.0f);
}
