// SPDX-License-Identifier: Apache-2.0
//! Benchmark phases: hashing, parallel ingest and catalog publication.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use noetaryn_catalog::database::testcluster::{ClusterOptions, TestCluster};
use noetaryn_catalog::{backup, Catalog, Verification};
use noetaryn_store::platform::parallel::{available_jobs, run_pool};
use noetaryn_store::testdata::SyntheticReader;
use noetaryn_store::{
    CasOptions, Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, PutOutcome,
    SegmentedBuilder,
};
use serde_json::{json, Value};

use crate::{runtime, Res};

use super::*;

pub(super) fn hash_phase() -> Res<Value> {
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

pub(super) fn ingest_phase(dir: &Path, jobs: usize, total: u64, object_bytes: u64, keep: bool) -> Res<Value> {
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

pub(super) fn catalog_phase(dir: &Path, n: u64, object_bytes: u64, jobs: usize, keep: bool) -> Res<Value> {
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
