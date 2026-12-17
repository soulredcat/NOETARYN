// SPDX-License-Identifier: Apache-2.0
//! Kernel names, launch geometry and kernel arguments.

use cudarc::driver::LaunchConfig;

pub(super) const KERNEL_NAMES: [&str; 18] = [
    "embed",
    "layernorm_fwd",
    "layernorm_bwd_dx",
    "ln_param_partial",
    "colsum_partial",
    "sum_chunks",
    "bias_rows",
    "gelu_fwd",
    "gelu_bwd",
    "split_cols",
    "merge_cols",
    "causal_softmax",
    "softmax_bwd",
    "xent",
    "embed_bwd_tok",
    "embed_bwd_pos",
    "sumsq_partial",
    "adamw",
];

/// Threads per block; the reductions need a power of two.
pub(super) const BLOCK: u32 = 256;
/// Rows per partial sum in column reductions (bias and LayerNorm gradients).
pub(super) const ROWS_PER_CHUNK: usize = 64;
/// Elements per partial sum of the gradient norm.
pub(super) const NORM_CHUNK: usize = 1 << 16;

pub(super) fn grid(count: usize) -> LaunchConfig {
    let blocks = count.div_ceil(BLOCK as usize).clamp(1, 65_535) as u32;
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

pub(super) fn per_row(rows: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

/// Kernel argument (pointers are raw device addresses).
#[derive(Clone, Copy)]
pub(super) enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

pub(super) fn int(v: usize) -> A {
    A::I(i32::try_from(v).expect("dimension exceeds i32"))
}

pub(super) fn long(v: usize) -> A {
    A::L(v as i64)
}
