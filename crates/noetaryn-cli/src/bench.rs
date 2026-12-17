// SPDX-License-Identifier: Apache-2.0
//! `bench`: throughput measurements for experiment E001. Every number in the
//! report is measured on the given machine and filesystem; nothing is
//! extrapolated. Inputs are deterministic synthetic streams (SplitMix64), so
//! runs are reproducible and never touch research data.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Args;
use noetaryn_catalog::testcluster::{ClusterOptions, TestCluster};
use noetaryn_catalog::{backup, Catalog, Verification};
use noetaryn_store::parallel::{available_jobs, run_pool};
use noetaryn_store::sys::{resource_usage, ResourceUsage};
use noetaryn_store::testdata::SyntheticReader;
use noetaryn_store::{
    CasOptions, Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, PutOutcome,
    SegmentedBuilder,
};
use serde_json::{json, Value};

use crate::{print, runtime, Res};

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

struct Meter {
    start: Instant,
    before: ResourceUsage,
    phase_peak: bool,
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Resets the kernel's peak-RSS watermark (VmHWM) for this process, so each
/// phase reports its own peak rather than the lifetime maximum. Linux >= 4.0.
fn reset_peak_rss() -> bool {
    fs::write("/proc/self/clear_refs", "5").is_ok()
}

fn vm_hwm_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let kib = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.trim().trim_end_matches("kB").trim().parse::<u64>().ok()?;
    Some(kib * 1024)
}

impl Meter {
    fn start() -> Res<Self> {
        let phase_peak = reset_peak_rss();
        Ok(Self { start: Instant::now(), before: resource_usage()?, phase_peak })
    }

    fn finish(self, bytes: u64, items: u64) -> Res<Value> {
        let secs = self.start.elapsed().as_secs_f64().max(1e-9);
        let after = resource_usage()?;
        let user = after.user_cpu_seconds - self.before.user_cpu_seconds;
        let sys = after.system_cpu_seconds - self.before.system_cpu_seconds;
        let (peak, scope) = match (self.phase_peak, vm_hwm_bytes()) {
            (true, Some(b)) => (b, "phase"),
            _ => (after.peak_rss_bytes, "process"),
        };
        Ok(json!({
            "seconds": round3(secs),
            "bytes": bytes,
            "items": items,
            "mib_per_s": round3(bytes as f64 / MIB as f64 / secs),
            "items_per_s": round3(items as f64 / secs),
            "user_cpu_s": round3(user),
            "sys_cpu_s": round3(sys),
            "avg_busy_cpus": round3((user + sys) / secs),
            "storage_read_bytes": after.storage_read_bytes.saturating_sub(self.before.storage_read_bytes),
            "storage_write_bytes": after.storage_write_bytes.saturating_sub(self.before.storage_write_bytes),
            "peak_rss_bytes": peak,
            "peak_rss_scope": scope,
        }))
    }
}

fn note(msg: impl AsRef<str>) {
    eprintln!("bench: {}", msg.as_ref());
}

fn host() -> Value {
    let cpu = fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| {
        t.lines()
            .find_map(|l| l.strip_prefix("model name").and_then(|r| r.split_once(':')).map(|(_, v)| v.trim().to_owned()))
    });
    let mem_kib = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
        t.lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
    });
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|s| s.trim().to_owned());
    json!({
        "cpu_model": cpu,
        "logical_cpus_available": available_jobs(),
        "mem_total_bytes": mem_kib.map(|k| k * 1024),
        "kernel": kernel,
    })
}

fn sysfs(path: PathBuf) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

/// Mount, filesystem type and backing device of `dir`.
fn filesystem(dir: &Path) -> Value {
    let Ok(dir) = fs::canonicalize(dir) else { return Value::Null };
    let Ok(text) = fs::read_to_string("/proc/self/mountinfo") else { return Value::Null };
    let mut best: Option<(PathBuf, String, String)> = None;
    for line in text.lines() {
        let Some((pre, post)) = line.split_once(" - ") else { continue };
        let Some(mount) = pre.split(' ').nth(4) else { continue };
        let mount = PathBuf::from(mount.replace("\\040", " "));
        let mut post = post.split(' ');
        let (Some(fstype), Some(source)) = (post.next(), post.next()) else { continue };
        if dir.starts_with(&mount) && best.as_ref().is_none_or(|(m, _, _)| mount.as_os_str().len() >= m.as_os_str().len()) {
            best = Some((mount, fstype.to_owned(), source.to_owned()));
        }
    }
    let Some((mount, fstype, source)) = best else { return Value::Null };
    let disk = source.strip_prefix("/dev/").and_then(|dev| {
        let node = fs::canonicalize(Path::new("/sys/class/block").join(dev)).ok()?;
        let disk = if node.join("partition").exists() { node.parent()?.to_path_buf() } else { node };
        let name = disk.file_name()?.to_string_lossy().into_owned();
        Some(json!({
            "name": name,
            "model": sysfs(disk.join("device/model")),
            "rotational": sysfs(disk.join("queue/rotational")).map(|r| r == "1"),
        }))
    });
    json!({ "path": dir.display().to_string(), "mount": mount.display().to_string(), "fstype": fstype, "source": source, "disk": disk })
}

fn hash_phase() -> Res<Value> {
    let len = 256 * MIB;
    let mut buf = vec![0u8; len as usize];
    let m = Meter::start()?;
    SyntheticReader::new(1, len).read_exact(&mut buf)?;
    let generator = m.finish(len, 1)?;

    let rounds = 8u64;
    let m = Meter::start()?;
    for _ in 0..rounds {
        std::hint::black_box(Digest::of(std::hint::black_box(&buf)));
    }
    let single = m.finish(len * rounds, rounds)?;

    let threads = available_jobs() as u64;
    let per_thread = 4u64;
    let m = Meter::start()?;
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                for _ in 0..per_thread {
                    std::hint::black_box(Digest::of(std::hint::black_box(&buf)));
                }
            });
        }
    });
    let all = m.finish(len * per_thread * threads, per_thread * threads)?;
    Ok(json!({
        "buffer_bytes": len,
        "synthetic_generator": generator,
        "sha256_one_thread": single,
        "sha256_all_threads": { "threads": threads, "result": all },
    }))
}

fn ingest_phase(dir: &Path, jobs: usize, total: u64, object_bytes: u64, keep: bool) -> Res<Value> {
    let root = dir.join(format!("ingest-j{jobs:02}"));
    let cas = LocalCas::init(&root, CasOptions { drop_cache: true, ..CasOptions::default() })?;
    let count = (total / object_bytes).max(1);
    let m = Meter::start()?;
    run_pool(
        jobs,
        |emit| {
            for i in 0..count {
                if !emit(i) {
                    break;
                }
            }
            Ok(())
        },
        |i: u64| -> Res<()> {
            let r = cas.put(&mut SyntheticReader::new(i, object_bytes))?;
            if r.outcome != PutOutcome::Stored {
                return Err(format!("object {i}: expected a new object, got {:?}", r.outcome).into());
            }
            Ok(())
        },
    )?;
    let ingest = m.finish(count * object_bytes, count)?;

    // Written pages were evicted (POSIX_FADV_DONTNEED after fdatasync), so
    // this re-hash reads from the device; storage_read_bytes shows how much.
    let m = Meter::start()?;
    let report = cas.fsck(jobs)?;
    if !report.is_clean() || report.objects_verified != count {
        return Err(format!("fsck after ingest is not clean: {report:?}").into());
    }
    let verify = m.finish(report.bytes_verified, report.objects_verified)?;
    drop(cas);
    if !keep {
        fs::remove_dir_all(&root)?;
    }
    Ok(json!({ "jobs": jobs, "objects": count, "object_bytes": object_bytes, "ingest": ingest, "verify_cold": verify }))
}

fn catalog_phase(dir: &Path, n: u64, object_bytes: u64, jobs: usize, keep: bool) -> Res<Value> {
    let work = dir.join(format!("catalog-{n}"));
    fs::create_dir(&work)?;
    let cluster = TestCluster::start_with(&ClusterOptions { data_parent: Some(work.clone()), durable: true })
        .ok_or("PostgreSQL server binaries (initdb, pg_ctl) not found")?;
    let cas = Arc::new(LocalCas::init(work.join("cas"), CasOptions::default())?);

    note(format!("catalog: ingesting {n} objects of {object_bytes} bytes"));
    let slots: Vec<OnceLock<Digest>> = (0..n).map(|_| OnceLock::new()).collect();
    let m = Meter::start()?;
    run_pool(
        jobs,
        |emit| {
            for i in 0..n {
                if !emit(i) {
                    break;
                }
            }
            Ok(())
        },
        |i: u64| -> Res<()> {
            let r = cas.put(&mut SyntheticReader::new((1 << 40) | i, object_bytes))?;
            let _ = slots[i as usize].set(r.digest);
            Ok(())
        },
    )?;
    let ingest = m.finish(n * object_bytes, n)?;

    let m = Meter::start()?;
    let mut segments = 0u64;
    let mut sink = |seg: EncodedManifest| -> Res<()> {
        cas.put_bytes(&seg.bytes)?;
        segments += 1;
        Ok(())
    };
    let mut builder = SegmentedBuilder::new(ManifestKind::Tokens, vec![], BTreeMap::new())?;
    for (i, slot) in slots.iter().enumerate() {
        let sha256 = *slot.get().ok_or("internal: unfinished ingest slot")?;
        builder.push(ObjectRef { role: format!("shard/{i:010}"), sha256, bytes: object_bytes }, &mut sink)?;
    }
    let root = builder.finish(&mut sink)?;
    cas.put_bytes(&root.bytes)?;
    let build = m.finish(0, n)?;
    drop(slots);

    let spec = cluster.spec("noetaryn");
    let store: Arc<dyn ObjectStore> = cas.clone();
    let backup_dir = work.join("backup");
    let rt = runtime()?;
    let result = rt.block_on(async {
        let mut c = Catalog::connect(&spec).await?;
        c.migrate().await?;

        note("catalog: publishing manifest tree");
        let m = Meter::start()?;
        let receipt = c.publish_tree(store.clone(), root.digest, Verification::PresenceAndSize, jobs).await?;
        let publish = m.finish(0, n)?;
        let status = c.status().await?;
        let db_bytes: i64 = c.client().query_one("SELECT pg_database_size(current_database())", &[]).await?.get(0);

        note("catalog: verifying references");
        let m = Meter::start()?;
        let quick = c.verify_references(store.clone(), Verification::PresenceAndSize, jobs).await?;
        let verify_presence = m.finish(quick.bytes, quick.checked)?;
        let m = Meter::start()?;
        let full = c.verify_references(store.clone(), Verification::Full, jobs).await?;
        let verify_full = m.finish(full.bytes, full.checked)?;
        if !quick.is_clean() || !full.is_clean() {
            return Err(format!("integrity check failed: {quick:?} {full:?}").into());
        }

        let m = Meter::start()?;
        let rec = c.reconcile(cas.clone(), Duration::ZERO).await?;
        let reconcile = m.finish(0, rec.scanned)?;
        if rec.orphans != 0 {
            return Err(format!("unexpected orphans: {rec:?}").into());
        }

        note("catalog: backup and restore");
        let m = Meter::start()?;
        let made = backup::backup(&mut c, store.clone(), &backup_dir, jobs).await?;
        let backup = m.finish(made.object_bytes + made.catalog_dump_bytes, made.object_count)?;
        cluster.create_database("restored");
        let m = Meter::start()?;
        let restored = backup::restore(&backup_dir, &cluster.spec("restored"), &work.join("restored-cas"), jobs).await?;
        let restore = m.finish(restored.object_bytes, restored.objects)?;
        if restored.objects != status.objects {
            return Err(format!("restored {} of {} objects", restored.objects, status.objects).into());
        }

        Ok::<Value, Box<dyn std::error::Error + Send + Sync>>(json!({
            "objects": n,
            "object_bytes": object_bytes,
            "segments": segments,
            "root_manifest_bytes": root.bytes.len(),
            "newly_published": receipt.newly_published,
            "catalog_rows": status,
            "database_bytes": db_bytes,
            "database_bytes_per_object": round3(db_bytes as f64 / status.objects as f64),
            "postgres": { "durable": true, "fsync": "on", "data_on_filesystem_under_test": true },
            "ingest": ingest,
            "build_manifest_tree": build,
            "publish_tree_presence_and_size": publish,
            "verify_references_presence_and_size": verify_presence,
            "verify_references_full": verify_full,
            "reconcile": reconcile,
            "backup": backup,
            "restore": restore,
        }))
    });
    drop(rt);
    drop(cluster);
    drop(cas);
    if !keep {
        fs::remove_dir_all(&work)?;
    }
    result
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
