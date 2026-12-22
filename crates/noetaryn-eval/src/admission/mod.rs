// SPDX-License-Identifier: Apache-2.0
//! The independent re-run of the A1 admission exam (docs/experiments/A1.md),
//! the last criterion of stage 6's Exit Gate (docs/architecture/ADMISSION.md).
//! The evaluator draws the items from its own seed, decides them in the three
//! arms and scores them under the pre-registered rule. `en-v1` and the
//! Gopher/CCNet alternative live here only, as the exam's frozen baselines.

mod arms;
mod baseline;
mod defects;
mod draw;
mod gopher;
mod report;
mod run;

pub use draw::messages;
pub use run::admission_exam;

#[cfg(test)]
mod tests;
