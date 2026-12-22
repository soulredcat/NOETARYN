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
//! * Biographies in the form of bioS, with questions per attribute, for the
//!   retrieval and continual-learning gates.
//! * Plasticity streams: input- and label-permuted re-mappings of one base
//!   mapping, for the continual-learning gate.
//!
//! Seeds for every split are private (ADR-017): publishing this generator
//! does not publish the data.

pub const GENERATOR_VERSION: &str = "noetaryn-synth/1";

mod biography;
mod chains;
mod corpus;
mod english;
mod lexicon;
mod plasticity;
mod reasoning;
#[cfg(test)]
mod tests;

pub use biography::*;
pub use chains::*;
pub use corpus::*;
pub use english::*;
pub use plasticity::*;
use lexicon::*;
pub use reasoning::*;
