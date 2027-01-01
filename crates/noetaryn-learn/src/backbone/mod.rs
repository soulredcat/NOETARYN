// SPDX-License-Identifier: Apache-2.0
//! The hybrid Gated DeltaNet-2 backbone that replaces the Transformer
//! components (ADR-034, docs/architecture/BACKBONE.md): its shape and
//! parameter layout, and its CPU reference, written in f64 for
//! auditability. The reference covers Gated DeltaNet-2 recurrent mixers,
//! gated grouped-query attention with QK-Norm and hybrid RoPE/NoPE,
//! RMSNorm, adaptive SwiGLU, Attention Residuals, hierarchical recursion
//! through a shared core with learned exit gates, and the multi-objective
//! loss, each with a hand-derived adjoint. [`gradient_check`] verifies the
//! adjoint against finite differences on any declared shape. [`update`] is
//! the CPU reference of the Muon/AdamW hybrid optimizer.

mod check;
mod config;
mod layout;
mod network;
mod objective;
mod ops;
mod optimizer;
mod stack;
mod sublayer;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use sublayer::tests as sublayer_tests;

pub use check::*;
pub use config::*;
pub use layout::*;
pub use network::*;
pub use objective::{Loss, Objective};
pub use optimizer::*;
pub(crate) use sublayer::predecessors;
