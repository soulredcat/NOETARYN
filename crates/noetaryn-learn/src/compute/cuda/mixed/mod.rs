// SPDX-License-Identifier: Apache-2.0
//! The mixed-precision training step of the maximal engine (ADR-026).
//!
//! Trains the model of [`crate::model`] with AdamW like the FP32 engine, at
//! tensor-core speed:
//! - FP32 master weights and AdamW moments; a BF16 mirror of the weights,
//!   refreshed by the fused AdamW kernel, feeds every product.
//! - Products run through cuBLASLt ([`super::blas`]) with FP32 accumulation;
//!   biases, GELU, its derivative, residual additions and bias gradients are
//!   fused into their epilogues.
//! - Attention runs in NOETARYN's own kernels ([`super::attention`]).
//! - The residual stream, LayerNorm statistics and all gradient sums are
//!   FP32; LayerNorm forward and backward are one warp per row.
//! - Logits are computed a chunk of rows at a time with fused cross-entropy.
//! - The gradient norm and clipping factor stay on the device.
//!
//! Every reduction has a fixed order, so a run is bitwise reproducible on
//! the same device, driver and libraries. Results agree with the CPU oracle
//! within BF16 rounding (tests.rs).

mod backward;
mod buffers;
mod engine;
mod forward;
mod head;
#[cfg(test)]
mod tests;
mod update;

use super::attention::{Attention, Shape, Tensors};
use super::blas::{table_dir, Elem, Epilogue, Gemm, Lt, Operands};
use super::infer::InferEngine;
use super::*;
use buffers::*;

pub use engine::MixedEngine;
pub use update::MixedStepper;
