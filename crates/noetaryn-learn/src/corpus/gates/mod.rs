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

mod biography;
mod plasticity;
mod recall;
#[cfg(test)]
mod tests;
mod turns;

pub use biography::*;
pub use plasticity::*;
pub use recall::*;
pub use turns::*;
