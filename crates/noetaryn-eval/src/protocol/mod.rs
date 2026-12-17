// SPDX-License-Identifier: Apache-2.0
//! Evaluation protocols: the exam specification, candidate roles with fixed
//! submission slots and answer interfaces, and the decision rules. A
//! protocol is declared to the evaluator before its exam is sealed and can
//! never change afterwards, so rules and slots are fixed before any score
//! exists.

mod decide;
mod spec;
#[cfg(test)]
mod tests;

pub use decide::*;
pub use spec::*;

pub const PROTOCOL_FORMAT: &str = "noetaryn.evaluation-protocol";
pub const MAX_ANSWER_TOKENS: usize = 64;
pub const MAX_ITEMS_PER_FAMILY: usize = 100_000;
pub const MAX_DOCUMENTS: usize = 100_000;
pub const MAX_SLOTS: u32 = 64;
