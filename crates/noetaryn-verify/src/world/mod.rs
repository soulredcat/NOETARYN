// SPDX-License-Identifier: Apache-2.0
//! The claim world of the verification gate (docs/research/VERIFICATION.md,
//! "Innovation Gate protocol"): items generated from seeds with their truth
//! known by construction and decided by the exact engines, worded by
//! training templates or by held-out ones.
//! - `seeded`: the seeded streams and invented names;
//! - `arith`: arithmetic claims and chains, with false values off by one,
//!   with swapped digits or in another unit;
//! - `logic`: rule bases in the style of ProofWriter, by proof depth, world
//!   and sampling;
//! - `time`: contradictions, successions, different contexts and agreement;
//! - `catalog`: entities, timelines and sources, with independent sources,
//!   primary records, copiers and falsifiers;
//! - `status`: the gold statuses of its claims, and items to verify;
//! - `ripple`: direct, inverse, two-hop and alias queries over its true
//!   timelines, for continual learning.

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

use serde::{Deserialize, Serialize};

/// Which wordings an item may use: the first half of a kind's templates
/// train, the rest are held out for the exam's paraphrase split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Templates {
    Train,
    HeldOut,
}

impl Templates {
    fn draw(self, g: &mut Seeded, count: usize) -> usize {
        let half = count / 2;
        match self {
            Templates::Train => g.below(half as u64) as usize,
            Templates::HeldOut => half + g.below((count - half) as u64) as usize,
        }
    }
}

#[cfg(test)]
mod tests;
