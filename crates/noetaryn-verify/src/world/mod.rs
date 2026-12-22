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
//! - `time`: contradictions, successions, different contexts and agreement.

mod arith;
mod logic;
mod seeded;
mod time;

pub use arith::*;
pub use logic::*;
pub use seeded::*;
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
