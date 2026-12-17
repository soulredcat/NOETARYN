// SPDX-License-Identifier: Apache-2.0
//! G1: from-scratch neural baseline research on locally generated English
//! and reasoning data, trained on the GPU (deterministic CUDA backend). See
//! `docs/G1.md` and `docs/ACCELERATION.md`.
//!
//! * [`synth`]: original English grammar and reasoning task generators.
//! * [`tokenizer`]: fixed byte-level tokenizer.
//! * [`model`]: decoder-only transformer with a hand-derived backward pass.
//! * [`train`]: deterministic AdamW training loop over a [`train::Stepper`]
//!   backend, and resumable checkpoints.
//! * [`gpu`]: the CUDA training backend (cuBLAS + NVRTC kernels).
//! * [`reference`]: sequential CPU oracle that verifies the GPU backend.
//! * [`eval`], [`ngram`], [`stats`]: one evaluation path for candidate and
//!   baselines, Witten-Bell n-gram baseline, Wilson intervals.
//! * [`verdict`]: the pre-registered decision rules, applied mechanically.

pub mod dataset;
pub mod eval;
pub mod gpu;
pub mod kernels;
pub mod model;
pub mod ngram;
pub mod parallel;
pub mod reference;
pub mod rng;
pub mod stats;
pub mod synth;
pub mod tokenizer;
pub mod train;
pub mod verdict;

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
