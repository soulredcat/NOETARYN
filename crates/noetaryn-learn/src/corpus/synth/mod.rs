// SPDX-License-Identifier: Apache-2.0
//! Synthetic, locally generated data for G1. Every byte comes from this
//! program and its seeds: no third-party text (rights are unambiguous) and
//! the generating distribution is fully known, so held-out results can be
//! interpreted exactly. Natural language is English only (ADR-018).
//!
//! * English: an original grammar with number agreement that must hold
//!   across prepositional phrases and relative clauses (long-distance
//!   dependencies an n-gram model cannot see).
//! * Reasoning families: string reversal, decimal addition and multi-hop
//!   variable binding, each with an in-distribution held-out split and an
//!   out-of-distribution (longer / more hops) split.
//!
//! Seeds for every split are private (ADR-017): publishing this generator
//! does not publish the data.

pub const GENERATOR_VERSION: &str = "noetaryn-synth/1";

mod chains;
mod corpus;
mod english;
mod lexicon;
mod reasoning;
#[cfg(test)]
mod tests;

pub use chains::*;
pub use corpus::*;
pub use english::*;
use lexicon::*;
pub use reasoning::*;
