// SPDX-License-Identifier: Apache-2.0
//! Normalized English documents, shared by B1 ingestion (`noetaryn-data`)
//! and the independent evaluator (`noetaryn-eval`), so both read the same
//! records and decide near-duplicates the same way:
//! - `document`: the record format of a normalized pool and its content identity;
//! - `neardup`: MinHash candidate selection, confirmed by exact shingle sets;
//! - `stream`: a pool as a byte stream whose every object is checked against
//!   the manifest tree, the only way the evaluator's account reads a pool.

mod document;
mod neardup;
mod stream;

pub use document::*;
pub use neardup::*;
pub use stream::*;

#[cfg(test)]
mod tests;
