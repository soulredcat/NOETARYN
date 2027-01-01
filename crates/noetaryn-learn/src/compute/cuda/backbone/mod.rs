// SPDX-License-Identifier: Apache-2.0
//! The backbone on CUDA (docs/architecture/BACKBONE.md, P2): FP32 forward
//! and backward of batches of windows through the whole hybrid Gated
//! DeltaNet-2 backbone. It follows the f64 reference in [`crate::backbone`]
//! sublayer by sublayer and is checked against it by [`parity`]. This is
//! the prototype of ADR-035: products through cuBLASLt, every other step a
//! plain kernel compiled with NVRTC (`kernels/`), every reduction in a fixed
//! order. Profiling decides its optimization. [`BackboneStepper`] trains
//! with it.

mod attention;
mod delta;
mod device;
mod check;
mod engine;
mod infer;
mod recur;
mod stack;
mod stepper;
mod tape;
#[cfg(test)]
mod tests;

pub use engine::BackboneEngine;
pub use infer::{infer_parity, BackboneInference, InferParity, Readout};
pub use check::{parity, profile, EngineParity, EngineProfile, KernelTime};
pub use stepper::BackboneStepper;
