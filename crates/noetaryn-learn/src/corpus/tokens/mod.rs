// SPDX-License-Identifier: Apache-2.0
//! Training input from a published token manifest (B1): the token shards
//! that `noetaryn-data tokenize` encoded a training pool into, read from the
//! CAS and checked against the tokenizer v2 the manifest names. A fixed
//! share of documents, chosen by the SHA-256 of their shard and position,
//! is held out for validation, the same for every run on the manifest.

mod dialogue;
mod load;
#[cfg(test)]
mod tests;

pub use dialogue::{assistant_ranges, assistant_windows};
pub use load::*;
