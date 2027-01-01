// SPDX-License-Identifier: Apache-2.0
//! The claim world of the verification gate (docs/research/VERIFICATION.md,
//! "Innovation Gate protocol"): items generated from seeds with their truth
//! known by construction and decided by the exact engines, worded by
//! training templates or by held-out ones.
//! - `seeded`: the seeded streams, invented names and wording draws;
//! - `arith`: arithmetic claims and chains, with false values off by one,
//!   with swapped digits or in another unit;
//! - `logic`: rule bases in the style of ProofWriter, by proof depth, world
//!   and sampling;
//! - `time`: contradictions, successions, different contexts and agreement;
//! - `catalog`: entities, timelines and sources, with independent sources,
//!   primary records, copiers and falsifiers;
//! - `status`: the gold statuses of its claims, and items to verify;
//! - `ripple`: direct, inverse, two-hop and alias queries over its true
//!   timelines, for continual learning, and year swaps of the store of one
//!   year for a later one's, for retrieval.

mod arith;
mod catalog;
mod logic;
mod ripple;
mod seeded;
mod status;
mod time;

pub use arith::*;
pub use catalog::*;
pub use logic::*;
pub use ripple::*;
pub use seeded::*;
pub use status::*;
pub use time::*;

#[cfg(test)]
mod tests;
