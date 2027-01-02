// SPDX-License-Identifier: Apache-2.0
//! Training of the hybrid Gated DeltaNet-2 backbone
//! (docs/architecture/BACKBONE.md): its run configuration, the
//! deterministic loop over a [`BackboneBackend`] (the CUDA backend is
//! [`crate::compute::cuda::backbone::BackboneStepper`]), validation in bits
//! per byte, its learning-rate schedules with decays branched from stable
//! checkpoints onto the parent's data or data of their own, and resumable
//! checkpoints. Batches are sampled on the host
//! from the seeded sampler, so the data order depends only on the seed,
//! from one stream or from the branches of a registered mixture.

mod checkpoint;
mod config;
mod decay;
mod mixed;
mod run;
mod schedule;
#[cfg(test)]
pub(crate) mod tests;

pub use checkpoint::*;
pub use config::*;
pub use decay::{branch_onto, decay_state, DecayData, DecayStart};
pub use mixed::train_backbone_mixed;
pub use run::*;
pub use schedule::{branch, Cooldown, Schedule};
