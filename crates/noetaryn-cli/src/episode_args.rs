// SPDX-License-Identifier: Apache-2.0
//! Operator arguments for episodic memory.

use std::path::PathBuf;
use clap::Subcommand;
use noetaryn_store::Digest;
use crate::args::{JobsArg, PgArg};

#[derive(Debug, Subcommand)]
pub(super) enum EpisodeCmd {
    /// Admit an explicitly reviewed complete conversation with finite retention.
    Import {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        record: PathBuf,
        #[arg(long)]
        checkpoint_manifest: Digest,
        #[arg(long)]
        reviewer: String,
        #[arg(long)]
        approval_evidence: String,
        #[arg(long)]
        retain_until_unix_ms: u64,
        #[arg(long, default_value_t = 16 * 1024 * 1024)]
        max_line_bytes: usize,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Inspect provenance and current access status without displaying the conversation.
    Info {
        #[command(flatten)]
        pg: PgArg,
        manifest: Digest,
    },
    /// List active episodes, bounded by the requested count.
    List {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long, default_value_t = 100)]
        limit: u32,
    },
    /// CPU lexical retrieval control over a bounded active episode set.
    Search {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
        #[arg(long, default_value_t = 10)]
        top: u32,
        /// Maximum cataloged logical bytes reserved for scan attempts.
        #[arg(long)]
        max_scan_bytes: Option<u64>,
        #[arg(long, default_value_t = 16 * 1024 * 1024)]
        max_line_bytes: usize,
    },
    /// Stream a verified active episode to standard output when explicitly requested.
    Export {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        manifest: Digest,
    },
    /// Withdraw future episodic access and retain the immutable audit history.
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
