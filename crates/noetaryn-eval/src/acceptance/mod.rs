// SPDX-License-Identifier: Apache-2.0
//! Phase 1 usability acceptance (docs/evaluation/ACCEPTANCE.md): sessions
//! over a private world of invented people, drawn from the exam's seed in
//! the held-out family, framed by the shared conversation pipeline and
//! answered by the frozen candidate turn by turn with its own replies in
//! the history:
//! - `exam`: the protocol's parameters and the drawn sessions;
//! - `score`: the judgement of each reply and the decision.

mod exam;
mod score;
#[cfg(test)]
mod tests;

pub use exam::*;
pub use score::*;
