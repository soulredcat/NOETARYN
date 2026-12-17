// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-store`: operator CLI for the NOETARYN content-addressed object
//! store and its PostgreSQL catalog. Machine-readable JSON goes to stdout,
//! diagnostics to stderr. Exit status: 0 success, 1 error, 3 integrity
//! problems found (corrupt, missing or mis-sized objects).

mod bench;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use noetaryn_catalog::{backup, Catalog, ConnectionSpec, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_store::manifest::MAX_MANIFEST_BYTES;
use noetaryn_store::parallel::{available_jobs, run_pool};
use noetaryn_store::{
    CasOptions, Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, PutOutcome,
    SegmentedBuilder, VerifyOutcome,
};
use serde_json::{json, Value};

pub(crate) type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const EXIT_INTEGRITY: u8 = 3;

#[derive(Debug, Parser)]
#[command(name = "noetaryn-store", version, about = "NOETARYN content-addressed object store and catalog")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Local content-addressed object store.
    #[command(subcommand)]
    Cas(CasCmd),
    /// Build and inspect manifests.
    #[command(subcommand)]
    Manifest(ManifestCmd),
    /// PostgreSQL catalog (the metadata authority).
    #[command(subcommand)]
    Catalog(CatalogCmd),
    /// Measure hashing, ingest, verification and catalog throughput (E001).
    Bench(bench::BenchArgs),
}

#[derive(Debug, Args)]
struct JobsArg {
    /// Parallel workers (default: every CPU this process may use).
    #[arg(long, default_value_t = available_jobs())]
    jobs: usize,
}

#[derive(Debug, Args)]
struct PgArg {
    /// libpq connection string. Default: $NOETARYN_PG, then NOETARYN_PG in
    /// ./.env. Prefer those: command lines are visible to other local users.
    #[arg(long)]
    pg: Option<String>,
}

#[derive(Debug, Subcommand)]
enum CasCmd {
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
enum ManifestCmd {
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
enum CatalogCmd {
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
    /// Report stored objects that no catalog record references (never deletes).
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

fn parse_key_value(s: &str) -> Result<(String, String), String> {
    s.split_once('=').map(|(k, v)| (k.to_owned(), v.to_owned())).ok_or_else(|| format!("expected key=value, got {s:?}"))
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("noetaryn-store: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Res<u8> {
    match cli.command {
        Command::Cas(cmd) => cas_cmd(cmd),
        Command::Manifest(cmd) => manifest_cmd(cmd),
        Command::Catalog(cmd) => runtime()?.block_on(catalog_cmd(cmd)),
        Command::Bench(args) => bench::run(args),
    }
}

pub(crate) fn runtime() -> Res<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread().enable_all().build()?)
}

pub(crate) fn print(value: &Value) -> Res<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(out)?;
    Ok(())
}

fn outcome(o: PutOutcome) -> &'static str {
    match o {
        PutOutcome::Stored => "stored",
        PutOutcome::Deduplicated => "deduplicated",
        PutOutcome::Repaired => "repaired",
    }
}

fn open_cas(root: &Path, drop_cache: bool) -> Res<Arc<LocalCas>> {
    Ok(Arc::new(LocalCas::open(root, CasOptions { drop_cache, ..CasOptions::default() })?))
}

fn cas_cmd(cmd: CasCmd) -> Res<u8> {
    match cmd {
        CasCmd::Init { root } => {
            LocalCas::init(&root, CasOptions::default())?;
            print(&json!({ "root": root.display().to_string(), "format_version": 1 }))?;
        }
        CasCmd::Put { root, files, jobs, drop_cache } => {
            let cas = open_cas(&root, drop_cache)?;
            let out = Mutex::new(io::stdout());
            run_pool(
                jobs.jobs,
                |emit| {
                    for f in &files {
                        if !emit(f) {
                            break;
                        }
                    }
                    Ok(())
                },
                |path: &PathBuf| -> Res<()> {
                    let r = cas.put_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
                    let line = json!({
                        "path": path.display().to_string(),
                        "sha256": r.digest,
                        "bytes": r.bytes,
                        "outcome": outcome(r.outcome),
                    });
                    writeln!(out.lock().unwrap_or_else(|e| e.into_inner()), "{line}")?;
                    Ok(())
                },
            )?;
        }
        CasCmd::Cat { root, digest } => {
            let cas = open_cas(&root, false)?;
            let mut reader = cas.open(&digest)?;
            let mut out = io::stdout().lock();
            io::copy(&mut reader, &mut out)?;
            out.flush()?;
        }
        CasCmd::Verify { root, digest } => {
            let cas = open_cas(&root, true)?;
            let (value, code) = match cas.verify(&digest)? {
                VerifyOutcome::Valid { bytes } => (json!({ "sha256": digest, "status": "valid", "bytes": bytes }), 0),
                VerifyOutcome::Missing => (json!({ "sha256": digest, "status": "missing" }), EXIT_INTEGRITY),
                VerifyOutcome::Corrupt { quarantined_as } => (
                    json!({ "sha256": digest, "status": "corrupt", "quarantined_as": quarantined_as.display().to_string() }),
                    EXIT_INTEGRITY,
                ),
            };
            print(&value)?;
            return Ok(code);
        }
        CasCmd::Fsck { root, jobs } => {
            let cas = open_cas(&root, true)?;
            let r = cas.fsck(jobs.jobs)?;
            print(&json!({
                "objects_verified": r.objects_verified,
                "bytes_verified": r.bytes_verified,
                "corrupt": r.corrupt.iter().map(|(d, p)| json!({ "sha256": d, "quarantined_as": p.display().to_string() })).collect::<Vec<_>>(),
                "vanished": r.vanished,
                "strays": r.strays.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "staging_files": r.staging_files,
                "clean": r.is_clean(),
            }))?;
            return Ok(if r.is_clean() { 0 } else { EXIT_INTEGRITY });
        }
        CasCmd::Recover { root } => {
            let r = LocalCas::recover(&root)?;
            print(&json!({ "staging_files_removed": r.staging_files_removed, "staging_bytes_removed": r.staging_bytes_removed }))?;
        }
    }
    Ok(0)
}

/// Stores one batch of files in parallel; results come back in input order.
fn ingest_batch(cas: &LocalCas, batch: &[(String, PathBuf)], jobs: usize) -> Res<Vec<ObjectRef>> {
    let slots: Vec<OnceLock<(Digest, u64)>> = (0..batch.len()).map(|_| OnceLock::new()).collect();
    run_pool(
        jobs,
        |emit| {
            for i in 0..batch.len() {
                if !emit(i) {
                    break;
                }
            }
            Ok(())
        },
        |i: usize| -> Res<()> {
            let path = &batch[i].1;
            let r = cas.put_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let _ = slots[i].set((r.digest, r.bytes));
            Ok(())
        },
    )?;
    batch
        .iter()
        .zip(slots)
        .map(|((role, _), slot)| {
            let (sha256, bytes) = slot.into_inner().ok_or("internal: unfinished ingest slot")?;
            Ok(ObjectRef { role: role.clone(), sha256, bytes })
        })
        .collect()
}

fn manifest_cmd(cmd: ManifestCmd) -> Res<u8> {
    match cmd {
        ManifestCmd::Build { cas, kind, parents, attrs, list, entries, jobs } => {
            let store = open_cas(&cas, true)?;
            let attributes: BTreeMap<String, String> = attrs.into_iter().collect();
            let mut builder = SegmentedBuilder::new(kind, parents, attributes)?;
            let mut segments = 0u64;
            let mut sink = |seg: EncodedManifest| -> Res<()> {
                store.put_bytes(&seg.bytes)?;
                segments += 1;
                Ok(())
            };
            let batch_len = jobs.jobs.max(1) * 32;
            let mut batch: Vec<(String, PathBuf)> = Vec::with_capacity(batch_len);
            let mut flush = |batch: &mut Vec<(String, PathBuf)>, builder: &mut SegmentedBuilder| -> Res<()> {
                for entry in ingest_batch(&store, batch, jobs.jobs)? {
                    builder.push(entry, &mut sink)?;
                }
                batch.clear();
                Ok(())
            };
            let listed = list.map(|p| -> Res<_> { Ok(BufReader::new(File::open(p)?).lines()) }).transpose()?;
            for line in listed.into_iter().flatten() {
                let line = line?;
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let (role, path) = line.split_once('\t').ok_or_else(|| format!("list line without TAB: {line:?}"))?;
                batch.push((role.to_owned(), PathBuf::from(path)));
                if batch.len() == batch_len {
                    flush(&mut batch, &mut builder)?;
                }
            }
            for e in entries {
                let (role, path) = e.split_once('=').ok_or_else(|| format!("expected role=path, got {e:?}"))?;
                batch.push((role.to_owned(), PathBuf::from(path)));
                if batch.len() == batch_len {
                    flush(&mut batch, &mut builder)?;
                }
            }
            flush(&mut batch, &mut builder)?;
            drop(flush);
            let leaves = builder.leaf_count();
            let root = builder.finish(&mut sink)?;
            store.put_bytes(&root.bytes)?;
            print(&json!({
                "manifest": root.digest,
                "kind": kind.as_str(),
                "leaves": leaves,
                "segments": segments,
                "bytes": root.bytes.len(),
            }))?;
        }
        ManifestCmd::Show { cas, digest } => {
            let store = open_cas(&cas, false)?;
            let bytes = store.read_small(&digest, MAX_MANIFEST_BYTES as u64)?;
            EncodedManifest::decode(bytes.clone())?;
            let mut out = io::stdout().lock();
            out.write_all(&bytes)?;
            writeln!(out)?;
        }
    }
    Ok(0)
}

/// Reads `key` from ./.env (KEY=value lines, optional quotes).
fn dotenv_value(key: &str) -> Res<Option<String>> {
    let path = Path::new(".env");
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
        eprintln!("noetaryn-store: warning: ./.env is readable by other users; run `chmod 600 .env`");
    }
    for line in text.lines() {
        let Some(value) = line.trim().strip_prefix(key).and_then(|r| r.strip_prefix('=')) else { continue };
        let value = value.trim();
        let unquoted = [('"', '"'), ('\'', '\'')]
            .iter()
            .find_map(|(a, b)| value.strip_prefix(*a).and_then(|v| v.strip_suffix(*b)))
            .unwrap_or(value);
        return Ok(Some(unquoted.to_owned()));
    }
    Ok(None)
}

impl PgArg {
    fn spec(&self) -> Res<ConnectionSpec> {
        let conninfo = match &self.pg {
            Some(s) => s.clone(),
            None => match std::env::var("NOETARYN_PG") {
                Ok(s) if !s.is_empty() => s,
                _ => dotenv_value("NOETARYN_PG")?
                    .ok_or("no catalog connection: pass --pg, set NOETARYN_PG, or put NOETARYN_PG=... in ./.env")?,
            },
        };
        Ok(ConnectionSpec::parse(&conninfo)?)
    }
}

fn verification(presence_only: bool) -> Verification {
    if presence_only {
        Verification::PresenceAndSize
    } else {
        Verification::Full
    }
}

async fn catalog_cmd(cmd: CatalogCmd) -> Res<u8> {
    match cmd {
        CatalogCmd::Migrate { pg } => {
            let spec = pg.spec()?;
            let mut c = Catalog::connect(&spec).await?;
            let r = c.migrate().await?;
            print(&json!({ "target": spec.describe(), "before": r.before, "after": r.after, "applied": r.applied }))?;
        }
        CatalogCmd::Status { pg } => {
            let spec = pg.spec()?;
            let c = Catalog::open(&spec).await?;
            print(&json!({ "target": spec.describe(), "status": c.status().await? }))?;
        }
        CatalogCmd::Publish { pg, cas, digest, presence_only, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let r = c.publish_tree(store, digest, verification(presence_only), jobs.jobs).await?;
            print(&json!({ "manifest": r.manifest, "newly_published": r.newly_published, "object_count": r.object_count }))?;
        }
        CatalogCmd::Verify { pg, cas, presence_only, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, true)?;
            let r = c.verify_references(store, verification(presence_only), jobs.jobs).await?;
            print(&json!({ "clean": r.is_clean(), "report": r }))?;
            return Ok(if r.is_clean() { 0 } else { EXIT_INTEGRITY });
        }
        CatalogCmd::Reconcile { pg, cas, grace_secs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let r = c.reconcile(open_cas(&cas, false)?, Duration::from_secs(grace_secs)).await?;
            print(&json!(r))?;
        }
        CatalogCmd::Register { pg, cas, digest } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let bytes = c.register_object(open_cas(&cas, false)?, digest).await?;
            print(&json!({ "sha256": digest, "bytes": bytes }))?;
        }
        CatalogCmd::Provenance { pg, object, source, status, evidence, transform, reviewer, unless_recorded } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            if unless_recorded {
                if let Some(id) = c.provenance_id(&object, &source).await? {
                    print(&json!({ "provenance_id": id, "existing": true, "admitted": c.object_admitted(&object).await? }))?;
                    return Ok(0);
                }
            }
            let id = c
                .record_provenance(&ProvenanceRecord {
                    object,
                    source_id: source,
                    acquired_at: std::time::SystemTime::now(),
                    rights_status: status,
                    rights_evidence: evidence,
                    transform_version: transform,
                    reviewer,
                })
                .await?;
            print(&json!({ "provenance_id": id, "admitted": c.object_admitted(&object).await? }))?;
        }
        CatalogCmd::Decide { pg, provenance, status, evidence, reviewer } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let id = c.decide_rights(provenance, status, &evidence, &reviewer).await?;
            print(&json!({ "decision_id": id, "provenance_id": provenance, "status": status.as_str() }))?;
        }
        CatalogCmd::Backup { pg, cas, out, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let m = backup::backup(&mut c, open_cas(&cas, true)?, &out, jobs.jobs).await?;
            print(&json!({ "backup": out.display().to_string(), "manifest": m }))?;
        }
        CatalogCmd::Restore { pg, backup: dir, cas, jobs } => {
            let r = backup::restore(&dir, &pg.spec()?, &cas, jobs.jobs).await?;
            print(&json!(r))?;
        }
    }
    Ok(0)
}
