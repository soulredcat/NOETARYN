// SPDX-License-Identifier: Apache-2.0
//! Evaluation on a CUDA device (ADR-026): batched document scoring and
//! greedy decoding with a key-value cache, as an [`Scorer`] that agrees with
//! the CPU scorer to FP32 rounding.
//!
//! Evaluation computes in FP32 whatever precision training used, so what a
//! candidate scores does not depend on the device that scored it:
//! - products are FP32 cuBLASLt products ([`super::blas`], never TF32) with
//!   the bias and GELU fused into their epilogues;
//! - attention is exact, over a key-value cache in device memory, with an
//!   online softmax (`attend.cu`);
//! - LayerNorm, the embedding and the cache are row kernels (`rows.cu`);
//!   likelihoods sum in FP64 with the CPU scorer's probability floor, and
//!   greedy decoding takes the first largest logit, as the CPU scorer does.
//!
//! Sequences of a batch run together, longest first; each keeps its own
//! positions and cache slot, so a batch decodes as if each sequence ran
//! alone. One sequence can also be extended a piece at a time, reading the
//! full logits of its next token (`InferEngine::extend`, for conversation).
//!
//! [`Scorer`]: crate::evaluation::scoring::Scorer

mod decode;
mod engine;
mod scorer;
#[cfg(test)]
mod tests;

use super::blas::{Elem, Epilogue, Gemm, Lt, Operands};
use super::*;

pub use engine::{InferEngine, EVALUATION_SHARE};
