// SPDX-License-Identifier: Apache-2.0
//! NOETARYN's causal attention kernels, optionally with a hole of skipped
//! keys per query (isolated trace steps): exact attention computed tile by
//! tile in on-chip memory with an online softmax, on BF16 tensor cores with
//! FP32 accumulation, and a deterministic backward pass (ADR-026).
//!
//! The forward pass reads the fused query-key-value product and writes the
//! per-head outputs and each query's log-sum-exp; the score matrix is never
//! stored. The backward pass rebuilds the probabilities from the
//! log-sum-exp and reduces every gradient in one fixed order, without
//! atomics, so results are bitwise reproducible. Kernels are CUDA C++ in
//! `*.cu`, compiled with NVRTC for the head dimension in use.

mod kernels;
#[cfg(test)]
mod tests;

use super::{err, GpuError};

pub use kernels::{Attention, Shape, Tensors};
