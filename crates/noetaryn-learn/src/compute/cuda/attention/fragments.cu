// SPDX-License-Identifier: Apache-2.0
// Shared definitions of the attention kernels: tile geometry, tensor-core
// fragments and asynchronous tile loads. Header-free for NVRTC: BF16 values
// travel as 16-bit integers and every special instruction is inline PTX
// (sm_80 or newer). HD, the head dimension, is set by the compiler options
// (a multiple of 16, at most 128).
//
// Fragment layouts are those of mma.m16n8k16 with g = lane / 4 and
// t = lane % 4: an A fragment holds rows g and g + 8, columns 2t, 2t + 1,
// 2t + 8 and 2t + 9 of a 16 x 16 tile; a B fragment holds rows 2t, 2t + 1,
// 2t + 8 and 2t + 9 of column g of a 16 x 8 tile; an accumulator holds rows
// g and g + 8, columns 2t and 2t + 1 of a 16 x 8 tile. The accumulators of
// two adjacent 16 x 8 tiles are, packed to BF16, the A fragment of their
// 16 x 16 union, so probabilities feed the next product without leaving
// registers.

typedef unsigned short bf16;
typedef unsigned int u32;

#define TILE 64              // rows of a key tile, and of a query tile in the backward pass
#define WARPS 4              // warps of a backward block, 16 rows each
#define THREADS (WARPS * 32)
#define FWD_WARPS 8          // warps of a forward block, 16 query rows each
#define FWD_THREADS (FWD_WARPS * 32)
#define LD (HD + 8)          // shared row stride: 8 consecutive rows hit distinct banks
#define NEG_INF __int_as_float(0xff800000)

// Shared-memory address of a generic pointer into shared memory.
__device__ __forceinline__ u32 smem(const void* p) {
  u32 a;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
  return a;
}

// Four 8 x 8 BF16 matrices; lane l gives the address of row l % 8 of matrix l / 8.
__device__ __forceinline__ void ldsm(u32* r, u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// The same four matrices, each transposed.
__device__ __forceinline__ void ldsm_t(u32* r, u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// c += a * b on BF16 tensor cores with FP32 accumulation.
__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two FP32 values rounded to nearest-even BF16; lo in the low half.
__device__ __forceinline__ u32 pack(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float lo_of(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi_of(u32 x) { return __uint_as_float(x & 0xffff0000u); }

__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// The A fragment of the 16 x 16 block (row r0, column c0) of a shared tile.
__device__ __forceinline__ void frag_a(u32* r, const bf16* tile, int r0, int c0, int lane) {
  ldsm(r, smem(tile + (r0 + (lane & 15)) * LD + c0 + (lane >> 4) * 8));
}

// B fragments of two adjacent 8-column tiles of op(B) = tile^T: rows r0..r0+15
// of the shared tile are the 16 output columns, columns c0..c0+15 the 16 inputs.
// r[0], r[1] serve columns r0..r0+7; r[2], r[3] serve r0+8..r0+15.
__device__ __forceinline__ void frag_bt(u32* r, const bf16* tile, int r0, int c0, int lane) {
  ldsm(r, smem(tile + (r0 + (lane >> 4) * 8 + (lane & 7)) * LD + c0 + ((lane >> 3) & 1) * 8));
}

// B fragments of two adjacent 8-column tiles of op(B) = tile: rows r0..r0+15
// of the shared tile are the 16 inputs, columns c0..c0+15 the outputs.
__device__ __forceinline__ void frag_b(u32* r, const bf16* tile, int r0, int c0, int lane) {
  ldsm_t(r, smem(tile + (r0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + c0 + (lane >> 4) * 8));
}

// Accumulators of 16 x 16 columns k..k+15 (tiles 2k8, 2k8 + 1) as an A fragment.
__device__ __forceinline__ void acc_to_a(u32* a, const float (*c)[4], int k8) {
  a[0] = pack(c[2 * k8][0], c[2 * k8][1]);
  a[1] = pack(c[2 * k8][2], c[2 * k8][3]);
  a[2] = pack(c[2 * k8 + 1][0], c[2 * k8 + 1][1]);
  a[3] = pack(c[2 * k8 + 1][2], c[2 * k8 + 1][3]);
}

// 16 bytes global -> shared, asynchronously; zero-filled when !valid.
__device__ __forceinline__ void cp16(u32 dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// NT threads start loading R rows of HD BF16 values (row stride `stride`)
// into a shared tile; rows at or past `rows` are zero.
template <int NT, int R>
__device__ __forceinline__ void load_tile(bf16* tile, const bf16* src, long long stride, int rows) {
  for (int c = threadIdx.x; c < R * (HD / 8); c += NT) {
    int r = c / (HD / 8), e = (c % (HD / 8)) * 8;
    bool ok = r < rows;
    cp16(smem(tile + r * LD + e), src + (ok ? r : 0) * stride + e, ok);
  }
}

// Starts loading TILE FP32 values; positions at or past `rows` are zero.
__device__ __forceinline__ void load_row_values(float* dst, const float* src, int rows) {
  for (int c = threadIdx.x; c < TILE; c += THREADS) {
    bool ok = c < rows;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem(dst + c)), "l"(src + (ok ? c : 0)), "r"(ok ? 4 : 0));
  }
}
