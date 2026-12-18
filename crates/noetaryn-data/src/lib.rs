// SPDX-License-Identifier: Apache-2.0
//! B1 ingestion of local sources into immutable, unsplit document pools;
//! training pools without the evaluator's hold-out; tokenizer v2 fitting and
//! token shards for training pools.

mod catalog;
mod dialogue;
mod pipeline;
mod quality;
mod source;
mod tokens;
mod wiki;

pub use catalog::{ingest, stage};
pub use source::Plan;
pub use tokens::{fit_tokenizer, split, tokenize, FitOptions};

#[cfg(test)]
mod tests;
