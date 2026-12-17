// SPDX-License-Identifier: Apache-2.0
//! `bench`: throughput measurements for experiment E001. Every number in the
//! report is measured on the given machine and filesystem; nothing is
//! extrapolated. Inputs are deterministic synthetic streams (SplitMix64), so
//! runs are reproducible and never touch research data.

mod host;
mod meter;
mod phases;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Args;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::CasOptions;
use serde_json::json;

use crate::{print, Res};

use host::*;
use meter::*;
use phases::*;

const MIB: u64 = 1 << 20;

#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Directory on the filesystem under test. Scratch subdirectories are
    /// created inside it and removed afterwards (unless --keep).
    #[arg(long)]
    dir: PathBuf,
    /// Bytes ingested for each worker-count setting, in GiB.
    #[arg(long, default_value_t = 2)]
    gib_per_run: u64,
    /// Size of each large object, in MiB.
    #[arg(long, default_value_t = 64)]
    object_mib: u64,
    /// Worker counts to measure.
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8,16")]
    jobs: Vec<usize>,
    /// Corpus sizes (object counts) pushed through the catalog phase (ingest,
    /// publish, verify, reconcile, backup, restore), each on a fresh durable
    /// ephemeral PostgreSQL cluster whose data directory is on the filesystem
    /// under test. Pass 0 to skip.
    #[arg(long, value_delimiter = ',', default_value = "10000,100000,1000000")]
    catalog_objects: Vec<u64>,
    #[arg(long, default_value_t = 4096)]
    catalog_object_bytes: u64,
    /// Also write the JSON report to this file.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Keep the scratch directories.
    #[arg(long)]
    keep: bool,
}

pub fn run(args: BenchArgs) -> Res<u8> {
    fs::create_dir_all(&args.dir)?;
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let object_bytes = args.object_mib.max(1) * MIB;
    let total = args.gib_per_run.max(1) << 30;

    note("hashing (in memory)");
    let hash = hash_phase()?;
    let mut ingest = Vec::new();
    for &jobs in &args.jobs {
        note(format!("ingest + cold verify with {jobs} worker(s)"));
        ingest.push(ingest_phase(&args.dir, jobs, total, object_bytes, args.keep)?);
    }
    let mut catalog = Vec::new();
    for &n in args.catalog_objects.iter().filter(|n| **n > 0) {
        catalog.push(catalog_phase(&args.dir, n, args.catalog_object_bytes, available_jobs(), args.keep)?);
    }
    let report = json!({
        "experiment": "E001",
        "tool": concat!("noetaryn-store ", env!("CARGO_PKG_VERSION")),
        "started_unix": started,
        "host": host(),
        "filesystem": filesystem(&args.dir),
        "parameters": {
            "bytes_per_run": total,
            "object_bytes": object_bytes,
            "jobs": args.jobs,
            "catalog_objects": args.catalog_objects,
            "catalog_object_bytes": args.catalog_object_bytes,
            "cas_buffer_bytes": CasOptions::default().buffer_bytes,
            "cas_pipeline_depth": CasOptions::default().pipeline_depth,
        },
        "hash": hash,
        "ingest": ingest,
        "catalog": catalog,
    });
    if let Some(out) = &args.out {
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    }
    print(&report)?;
    Ok(0)
}
