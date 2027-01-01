// SPDX-License-Identifier: Apache-2.0
//! B1 ingestion of local sources into immutable, unsplit document pools,
//! each unit decided by the knowledge admission engine; the engine's
//! reference model; training pools without the evaluator's hold-out;
//! tokenizer v2 fitting and token shards for training pools; subject labels
//! from the category links of a Wikipedia dump.

mod catalog;
mod dialogue;
mod item;
mod labels;
mod pipeline;
mod reference;
mod source;
mod tokens;
mod wiki;

pub use catalog::{ingest, stage};
pub use labels::label_subjects;
pub use reference::{fit_reference, ReferenceOptions};
pub use source::Plan;
pub use tokens::{fit_tokenizer, split, tokenize, FitOptions};

#[cfg(test)]
mod tests;
