// SPDX-License-Identifier: Apache-2.0
//! Tokenizer v2 fitting and token shards for a training pool: the B1 steps
//! after the evaluator hold-out (docs/phases/B1.md). Both read only
//! admitted shards of a pool whose split is "train", and publish what they
//! derive with rights inherited from it.

mod catalog;
mod fit;
mod pool;
mod shards;

pub use fit::{fit_tokenizer, FitOptions};
pub use shards::tokenize;
