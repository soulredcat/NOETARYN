// SPDX-License-Identifier: Apache-2.0
//! Deterministic AdamW training loop and resumable checkpoints.
//!
//! Each step samples `batch_sequences` windows from the packed token stream
//! on the host (so the data order depends only on the seed) and hands them to
//! a [`Stepper`], the compute backend: the CUDA backend ([`crate::compute::cuda`]) for
//! training, [`crate::compute::cpu::reference`] for verification. Checkpoints carry
//! parameters, optimizer moments, step and the data-sampler state, so a
//! resumed run continues the same trajectory bit for bit on the same backend.
//! A run may mix the branches of its knowledge tree by a registered rule
//! ([`mixture`]).

pub mod backbone;
mod batch;
mod checkpoint;
pub mod mixture;
mod packed;
mod run;
mod state;
mod stream;
#[cfg(test)]
mod tests;

pub use batch::*;
pub use checkpoint::*;
pub use packed::*;
pub use run::*;
pub use state::*;
pub use stream::*;
