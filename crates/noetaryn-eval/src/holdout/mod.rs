// SPDX-License-Identifier: Apache-2.0
//! Held-out documents of a natural-language pool (docs/phases/B1.md, step 3).
//! The evaluator reads the unsplit pool as a verified stream, selects
//! documents with its own secret seed, keeps their text and returns only
//! their identities. Before an exam is sealed it reads a training pool the
//! same way and checks it for the held-out documents and for exact and near
//! duplicates of them.

mod check;
mod draw;

pub use check::*;
pub use draw::*;

#[cfg(test)]
mod tests;
