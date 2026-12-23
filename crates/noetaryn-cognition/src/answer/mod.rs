// SPDX-License-Identifier: Apache-2.0
//! The standing of a reply before it reaches the user (BRAIN.md,
//! "Conversation pipeline"). Truth comes from exact checks and admitted
//! evidence, never from the model's fluency:
//! - `expression`: the one arithmetic expression a question may hold,
//!   valued by the exact engine of noetaryn-verify, and the value a reply
//!   states;
//! - `grounding`: semantic statements and earlier exchanges ranked for a
//!   question by BM25 over the postings of their words, and whether a reply
//!   states what a statement records;
//! - `standing`: the reply's standing from both, with its sources;
//! - `frame`: the turn as the model reads it, with what memory holds for it.

mod expression;
mod frame;
mod grounding;
mod standing;

pub use expression::*;
pub use frame::*;
pub use grounding::*;
pub use standing::*;

#[cfg(test)]
mod tests;
