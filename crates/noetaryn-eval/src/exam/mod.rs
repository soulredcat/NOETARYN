// SPDX-License-Identifier: Apache-2.0
//! Hidden exams: exposure keys of training shards, exam generation that
//! excludes them, and scoring of a candidate on the exam.

mod exposure;
mod generate;
mod score;
#[cfg(test)]
mod tests;

pub use exposure::*;
pub use generate::*;
pub use score::*;
