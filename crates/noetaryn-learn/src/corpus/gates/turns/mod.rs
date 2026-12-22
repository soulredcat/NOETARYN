// SPDX-License-Identifier: Apache-2.0
//! Multi-turn tasks of the working-state gate
//! (docs/research/WORKING-STATE.md): bAbI's first five task forms with their
//! facts spread over turns, and goal-oriented dialogue in the form of the
//! bAbI dialog tasks.

mod babi;
mod dialogue;
#[cfg(test)]
mod tests;

pub use babi::*;
pub use dialogue::*;
