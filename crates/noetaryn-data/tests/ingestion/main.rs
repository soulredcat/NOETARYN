// SPDX-License-Identifier: Apache-2.0
//! Native CLI and catalog checks on local, generated inputs: ingestion
//! through the admission engine, runs that extend an admitted pool, its
//! reference model fitted on raw
//! sources or on a training pool, training pools,
//! tokenizer v2 fitting, token shards, subject labels and the subject
//! placer. Every test runs against its own ephemeral native PostgreSQL
//! cluster and object store.

mod bootstrap;
mod cli;
mod extension;
mod fixture;
mod labels;
mod pipeline;
mod placement;
mod pools;
