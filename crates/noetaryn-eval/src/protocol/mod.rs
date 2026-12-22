// SPDX-License-Identifier: Apache-2.0
//! Evaluation protocols: the exam specification, candidate roles with fixed
//! submission slots and answer interfaces, and the decision rules; the
//! exam may include the working-state gate's turn tasks. A
//! protocol is declared to the evaluator before its exam is sealed and can
//! never change afterwards, so rules and slots are fixed before any score
//! exists.

mod decide;
mod limits;
mod spec;
#[cfg(test)]
mod tests;
mod turns;

pub use decide::*;
pub use limits::*;
pub use spec::*;
pub use turns::*;
