// SPDX-License-Identifier: Apache-2.0
//! Training pools and what is derived from them (docs/phases/B1.md): the
//! training pool without the evaluator's hold-out, then tokenizer v2 fitting
//! and token shards. Each reads only admitted shards of its input pool and
//! publishes what it derives with rights inherited from it.

pub(crate) mod catalog;
mod fit;
mod place;
pub(crate) mod pool;
mod shards;
mod split;
#[cfg(test)]
mod tests;

pub use fit::{fit_tokenizer, FitOptions};
pub use shards::tokenize;
pub use split::split;
