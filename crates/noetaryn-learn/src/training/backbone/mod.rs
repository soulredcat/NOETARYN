// SPDX-License-Identifier: Apache-2.0
//! Training of the hybrid Gated DeltaNet-2 backbone
//! (docs/architecture/BACKBONE.md): its run configuration, the
//! deterministic loop over a [`BackboneBackend`] (the CUDA backend is
//! [`crate::compute::cuda::backbone::BackboneStepper`]), validation in bits
//! per byte, and resumable checkpoints. Batches are sampled on the host
//! from the seeded sampler, so the data order depends only on the seed.

mod checkpoint;
mod config;
mod run;
#[cfg(test)]
pub(crate) mod tests;

pub use checkpoint::*;
pub use config::*;
pub use run::*;
