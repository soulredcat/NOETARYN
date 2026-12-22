// SPDX-License-Identifier: Apache-2.0
//! Command-line arguments.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use noetaryn_catalog::RightsStatus;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{
    Digest, ManifestKind,
};

use super::*;

#[derive(Debug, Parser)]
#[command(name = "noetaryn-store", version, about = "NOETARYN content-addressed object store and catalog")]
pub(super) struct Cli {
    #[command(subcommand)]
    pub(super) command: Command,
}

#[derive(Debug, Subcommand)]
pub(super) enum Command {
    /// Local content-addressed object store.
    #[command(subcommand)]
    Cas(CasCmd),
    /// Build and inspect manifests.
    #[command(subcommand)]
    Manifest(ManifestCmd),
    /// PostgreSQL catalog (the metadata authority).
    #[command(subcommand)]
    Catalog(CatalogCmd),
    /// Owner-approved episodic memory admission and access control.
    #[command(subcommand)]
    Episode(EpisodeCmd),
    /// Owner-reviewed semantic statements and their explicit relationships.
    #[command(subcommand)]
    Semantic(SemanticCmd),
    /// Owner-reviewed procedures and bounded task lookup.
    #[command(subcommand)]
    Procedure(ProcedureCmd),
    /// Measure hashing, ingest, verification and catalog throughput (E001).
    Bench(bench::BenchArgs),
}

#[derive(Debug, Args)]
pub(super) struct JobsArg {
    /// Parallel workers (default: every CPU this process may use).
    #[arg(long, default_value_t = available_jobs())]
    pub(super) jobs: usize,
}

#[derive(Debug, Args)]
pub(super) struct PgArg {
    /// libpq connection string. Default: $NOETARYN_PG, then NOETARYN_PG in
    /// ./.env. Prefer those: command lines are visible to other local users.
    #[arg(long)]
    pub(super) pg: Option<String>,
}

#[derive(Debug, Subcommand)]
pub(super) enum CasCmd {
    /// Create a store, or check that an existing one has the expected format.
    Init { root: PathBuf },
    /// Store files (in parallel); prints one JSON line per file.
    Put {
        root: PathBuf,
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[command(flatten)]
        jobs: JobsArg,
        /// Evict written data from the page cache (bulk ingest).
        #[arg(long)]
        drop_cache: bool,
        /// Store Zstandard copies (seekable format, compressed on every core)
        /// instead of raw ones. Compressed copies cannot be mapped.
        #[arg(long)]
        zstd: bool,
    },
    /// Stream an object to stdout; exits non-zero if it fails verification.
    Cat { root: PathBuf, digest: Digest },
    /// Re-hash one object (a corrupt object is quarantined).
    Verify { root: PathBuf, digest: Digest },
    /// Re-hash every object in parallel.
    Fsck {
        root: PathBuf,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Remove staging files left by interrupted writes (exclusive access).
    Recover { root: PathBuf },
}

#[derive(Debug, Subcommand)]
pub(super) enum ManifestCmd {
    /// Store files and a manifest listing them (segmented when it exceeds
    /// one document); prints the root digest.
    Build {
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        kind: ManifestKind,
        /// Parent manifest digest (repeatable).
        #[arg(long = "parent")]
        parents: Vec<Digest>,
        /// Attribute as key=value (repeatable).
        #[arg(long = "attr", value_parser = parse_key_value)]
        attrs: Vec<(String, String)>,
        /// File with one `role<TAB>path` entry per line (any length; streamed).
        #[arg(long)]
        list: Option<PathBuf>,
        /// Entries as role=path, in manifest order (after --list entries).
        entries: Vec<String>,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Print a stored manifest's canonical JSON.
    Show {
        #[arg(long)]
        cas: PathBuf,
        digest: Digest,
    },
}

#[derive(Debug, Subcommand)]
pub(super) enum CatalogCmd {
    /// Apply pending schema migrations (pinned by SHA-256).
    Migrate {
        #[command(flatten)]
        pg: PgArg,
    },
    /// Schema version and record counts.
    Status {
        #[command(flatten)]
        pg: PgArg,
    },
    /// Publish a stored manifest (and its segments) after verifying objects.
    Publish {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        digest: Digest,
        /// Check presence and size only (for objects this host just ingested).
        #[arg(long)]
        presence_only: bool,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Check every cataloged object against the store.
    Verify {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        presence_only: bool,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Report stored objects that no catalog record references (never deletes
    /// them) and erase leftover copies of tombstoned objects.
    Reconcile {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        /// Unreferenced objects younger than this may be in flight.
        #[arg(long, default_value_t = 86_400)]
        grace_secs: u64,
    },
    /// Verify a stored object and record it (needed before provenance).
    Register {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        digest: Digest,
    },
    /// Record where an object came from and its initial rights status.
    Provenance {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        object: Digest,
        #[arg(long)]
        source: String,
        #[arg(long)]
        status: RightsStatus,
        #[arg(long)]
        evidence: String,
        #[arg(long)]
        transform: String,
        #[arg(long)]
        reviewer: Option<String>,
        /// Record nothing when the object already has provenance from this
        /// source (makes repeated pipeline runs idempotent).
        #[arg(long)]
        unless_recorded: bool,
    },
    /// Check current rights of a published corpus manifest and its lineage.
    Admitted {
        #[command(flatten)]
        pg: PgArg,
        digest: Digest,
    },
    /// Append a rights decision for a provenance record.
    Decide {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        provenance: i64,
        #[arg(long)]
        status: RightsStatus,
        #[arg(long)]
        evidence: String,
        #[arg(long)]
        reviewer: String,
    },
    /// Legal deletion: tombstone objects whose rights are withdrawn, then
    /// erase every copy from the store. They can never be stored or admitted
    /// again.
    Tombstone {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        /// The legal basis of the deletion.
        #[arg(long)]
        reason: String,
        /// Who decided the deletion.
        #[arg(long)]
        by: String,
        #[arg(required = true)]
        digests: Vec<Digest>,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Record the catalog's legal deletions with an existing backup and erase
    /// those objects from it.
    PropagateErasures {
        #[command(flatten)]
        pg: PgArg,
        backup: PathBuf,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Consistent backup: catalog snapshot plus every referenced object.
    Backup {
        #[command(flatten)]
        pg: PgArg,
        #[arg(long)]
        cas: PathBuf,
        /// New directory to create (existing backups are never overwritten).
        out: PathBuf,
        #[command(flatten)]
        jobs: JobsArg,
    },
    /// Restore a backup into an empty database and a new store root.
    Restore {
        /// Target database (must not contain a noetaryn schema).
        #[command(flatten)]
        pg: PgArg,
        backup: PathBuf,
        /// Store root to restore objects into.
        #[arg(long)]
        cas: PathBuf,
        #[command(flatten)]
        jobs: JobsArg,
    },
}

pub(super) fn parse_key_value(s: &str) -> Result<(String, String), String> {
    s.split_once('=').map(|(k, v)| (k.to_owned(), v.to_owned())).ok_or_else(|| format!("expected key=value, got {s:?}"))
}
