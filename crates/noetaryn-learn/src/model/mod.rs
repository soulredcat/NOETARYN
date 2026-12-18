// SPDX-License-Identifier: Apache-2.0
//! Decoder-only transformer trained from random initialization: pre-LayerNorm
//! blocks, causal multi-head self-attention, tanh-GELU MLP, learned positions
//! and tied input/output embeddings; optionally, isolated steps in lookup
//! traces (steps.rs). The backward pass is derived by hand and
//! checked against finite differences (model/tests.rs). Parameters are one flat
//! f32 buffer described by a [`Layout`]; weight matrices are stored
//! `[in][out]`. Losses accumulate in f64.

mod backward;
mod forward;
mod layout;
pub mod ngram;
mod steps;
#[cfg(test)]
mod tests;
mod workspace;

pub use backward::*;
pub use forward::*;
pub use layout::*;
pub use steps::*;
pub use workspace::*;
