// SPDX-License-Identifier: Apache-2.0
//! The backbone's sublayers on one sequence, each with its hand-derived
//! adjoint: Attention Residuals over depth (residual.rs), adaptive SwiGLU
//! (ffn.rs), gated grouped-query attention with QK-Norm and RoPE or NoPE
//! (attention.rs), and the Gated DeltaNet-2 mixer (delta.rs) with its
//! recurrence and causal convolution (recurrence.rs). Parameters and
//! gradients are full f64 vectors addressed by the layout's offsets.

mod attention;
mod delta;
mod ffn;
mod recurrence;
mod residual;

pub(super) use attention::*;
pub(super) use delta::*;
pub(super) use ffn::*;
pub(super) use residual::*;
pub(crate) use recurrence::predecessors;
