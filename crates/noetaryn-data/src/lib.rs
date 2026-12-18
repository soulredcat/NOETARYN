// SPDX-License-Identifier: Apache-2.0
//! B1 ingestion of local sources into immutable, unsplit document pools.

mod catalog;
mod dedup;
mod dialogue;
mod pipeline;
mod quality;
mod source;
mod wiki;

pub use catalog::{ingest, stage};
pub use source::Plan;

#[cfg(test)]
mod tests;
