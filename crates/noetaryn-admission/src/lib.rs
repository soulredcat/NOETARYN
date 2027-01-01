// SPDX-License-Identifier: Apache-2.0
//! The Unified Knowledge Admission Engine (docs/architecture/ADMISSION.md,
//! ADR-038). It decides corpus documents and memory records under a pinned
//! policy, with NOETARYN's own reference model and one index of admitted
//! claims:
//! - `policy`: the versioned admission policy, its quality tiers and its identity;
//! - `text`: words and sentences, the units every signal reads;
//! - `reference`: the hashed unigram and bigram reference model, its fit and
//!   its calibrated thresholds;
//! - `signals`: the measured dimensions of a unit;
//! - `claims` and `knowledge`: canonical claims and the index of admitted ones;
//! - `engine`: decisions on corpus units;
//! - `memory`: decisions on structured memory claims.

mod claims;
mod engine;
mod knowledge;
mod memory;
mod policy;
mod reference;
mod signals;
mod text;

pub use engine::{Analysis, ClaimReport, Decision, Engine, Kind, Unit, Verdict};
pub use memory::{assess_memory, KnownClaim, MemoryClaim, MemoryDecision, ObjectForm};
pub use policy::{ClaimRules, Policy, ReferenceParams, Rule, Tier};
pub use reference::{Calibration, Reference, Sample};
pub use text::{sentences, words, Sentence, Word};
pub use signals::Signals;

/// Errors of this crate.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[cfg(test)]
mod tests;
