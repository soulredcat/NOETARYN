// SPDX-License-Identifier: Apache-2.0
//! Candidate-side evaluation: one scoring path for models and baselines,
//! interval statistics and the pre-registered verdict rules. Independent
//! evaluation is the separate `noetaryn-eval` crate.

pub mod backbone;
pub mod candidate;
pub mod scoring;
pub mod stats;
pub mod verdict;
pub mod windows;
#[cfg(test)]
mod tests;
