// SPDX-License-Identifier: Apache-2.0
//! Operator arguments for reviewed procedural memory.

use std::path::PathBuf;

use clap::Subcommand;
use noetaryn_catalog::ReviewStatus;
use noetaryn_store::Digest;

use crate::args::{JobsArg, PgArg};

#[derive(Debug, Subcommand)]
pub(super) enum ProcedureCmd {
    /// Admit a reviewed procedure with explicit source lineage and retention.
    Import {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        record: PathBuf,
        #[arg(long)]
        review_status: ReviewStatus,
        #[arg(long)]
        reviewer: String,
        #[arg(long)]
        review_evidence: String,
        #[arg(long)]
        retain_until_unix_ms: u64,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Inspect review, provenance and revision metadata without instruction text.
    Info {
        #[command(flatten)]
        pg: PgArg,
        manifest: Digest,
    },
    /// List reviewed audit metadata in manifest order, including inactive procedures.
    List {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        after: Option<Digest>,
        #[arg(long, default_value_t = 100)]
        limit: u32,
    },
    /// Retrieve reviewed procedures for an exact task concept.
    Lookup {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        task: String,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
    },
    /// Export a readable canonical record, including a retained historical version.
    Export {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        manifest: Digest,
    },
    /// Withdraw procedure access while preserving its review and revision history.
    Revoke {
        #[command(flatten)]
        pg: PgArg,
        manifest: Digest,
        #[arg(long)]
        reviewer: String,
        #[arg(long)]
        evidence: String,
    },
}
