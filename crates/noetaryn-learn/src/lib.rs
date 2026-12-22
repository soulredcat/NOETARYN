// SPDX-License-Identifier: Apache-2.0
//! G1: from-scratch neural baseline research on locally generated English
//! and reasoning data, trained on the GPU (deterministic CUDA backend). See
//! `docs/experiments/G1.md` and `docs/architecture/ACCELERATION.md`.
//!
//! * [`corpus`]: byte-level tokenizer, synthetic English grammar and reasoning
//!   generators, dataset files.
//! * [`model`]: decoder-only transformer (layout, CPU forward and
//!   hand-derived backward pass) and the Witten-Bell n-gram baseline.
//! * [`compute`]: the CPU oracle and the CUDA engine (mixed-precision
//!   training on cuBLASLt and NVRTC kernels, FP32 evaluation on the device).
//! * [`training`]: deterministic AdamW training loop over a
//!   [`training::Stepper`] backend, and resumable checkpoints.
//! * [`evaluation`]: one scoring path for candidate and baselines, Wilson
//!   intervals and the pre-registered verdict rules.
//! * [`support`]: shared utilities (seeded random numbers).

pub mod backbone;
pub mod compute;
pub mod corpus;
pub mod evaluation;
pub mod model;
pub mod support;
pub mod training;

/// Target features this binary was compiled for (they change floating-point
/// rounding, so results are reproducible per build configuration).
pub fn build_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    if cfg!(target_feature = "avx2") {
        f.push("avx2");
    }
    if cfg!(target_feature = "fma") {
        f.push("fma");
    }
    if cfg!(target_feature = "avx512f") {
        f.push("avx512f");
    }
    if f.is_empty() {
        f.push("baseline");
    }
    f
}
