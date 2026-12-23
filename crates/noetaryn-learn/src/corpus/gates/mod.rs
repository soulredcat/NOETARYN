// SPDX-License-Identifier: Apache-2.0
//! Generators of the stage 7 gates' tasks (docs/architecture/BRAIN.md). The
//! independent evaluator draws its exams from them with seeds it keeps
//! private (ADR-017), so publishing a generator does not publish the data.
//!
//! * Biographies in the form of bioS, with questions per attribute, for the
//!   retrieval and continual-learning gates.
//! * Plasticity streams: input- and label-permuted re-mappings of one base
//!   mapping, for the continual-learning gate.
//! * Turn tasks: bAbI's first five task forms with their facts spread over
//!   turns, for the working-state gate.
//! * Synthetic recall in token ids: multi-query associative recall and
//!   recall after interference, for Track A of the neural-memory gate.
//! * Variable tracking in RULER's form and state tracking over the groups
//!   S5, A5 and A4 × Z5, for the working-state gate.
//! * Needles in RULER's multi-key, multi-value and multi-query form with
//!   near-duplicate distractors, for the test-time adaptation gate.
//! * Puzzles that need search: mazes with a long, unique shortest path and
//!   Sudoku puzzles beyond singles, for the working-state gate.
//! * Grounded conversations over biographies held as statements in memory,
//!   for the conversation pipeline's training and acceptance tests, with
//!   the training family's many question wordings.

mod biography;
mod grounded;
mod groups;
mod needles;
mod plasticity;
mod puzzles;
mod recall;
#[cfg(test)]
mod tests;
mod tracking;
mod turns;
mod wordings;

pub use biography::*;
pub use grounded::*;
pub use groups::*;
pub use needles::*;
pub use plasticity::*;
pub use puzzles::*;
pub use recall::*;
pub use tracking::*;
pub use turns::*;
pub use wordings::*;
