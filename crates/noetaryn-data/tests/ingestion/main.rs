// SPDX-License-Identifier: Apache-2.0
//! Native CLI and catalog checks on local, generated inputs: ingestion
//! through the admission engine, its reference model, training pools,
//! tokenizer v2 fitting, token shards and subject labels. Every test runs
//! against its own ephemeral native PostgreSQL cluster and object store.

mod cli;
mod fixture;
mod labels;
mod pipeline;
mod pools;
