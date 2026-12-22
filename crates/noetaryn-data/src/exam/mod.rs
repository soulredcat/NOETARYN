// SPDX-License-Identifier: Apache-2.0
//! The A1 admission exam (docs/experiments/A1.md): draws from a training pool
//! and from the staged non-English messages, the registered defect classes,
//! the three arms and their scores. It is the qualification that decides
//! between `en-v1` and the Unified Knowledge Admission Engine, and it is
//! removed with the arm that loses (AGENTS.md section 0).

mod arms;
mod defects;
mod draw;
mod gopher;
mod report;
mod run;

pub use run::admission_exam;

#[cfg(test)]
mod tests;
