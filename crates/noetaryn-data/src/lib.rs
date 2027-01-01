// SPDX-License-Identifier: Apache-2.0
//! B1 ingestion of local sources into immutable, unsplit document pools,
//! each unit decided by the knowledge admission engine; the engine's
//! reference model, the first one fitted on reviewed raw sources; training pools without the evaluator's hold-out;
//! tokenizer v2 fitting and token shards for training pools; subject labels
//! from the category links of a Wikipedia dump and the certified placer that
//! places documents by subject.

mod catalog;
mod dialogue;
mod item;
mod pipeline;
mod reference;
mod source;
mod subjects;
mod tokens;
mod wiki;

pub use catalog::{ingest, stage};
pub use reference::{fit_bootstrap_reference, fit_reference, ReferenceOptions};
pub use source::Plan;
pub use subjects::{fit_placer, label_subjects, PlacerOptions};
pub use tokens::{fit_tokenizer, split, tokenize, FitOptions};

#[cfg(test)]
mod tests;
