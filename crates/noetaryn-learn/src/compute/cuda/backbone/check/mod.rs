// SPDX-License-Identifier: Apache-2.0
//! Qualification of the engine: parity of its objective and gradient with
//! the CPU reference, and the profile of a training step that decides its
//! optimization (ADR-035).

mod parity;
mod profile;

pub(super) use parity::{windows, FLOOR, MARGIN, PERTURBATIONS, ROUNDOFF};
pub use parity::{parity, EngineParity};
pub use profile::{profile, EngineProfile, KernelTime};
