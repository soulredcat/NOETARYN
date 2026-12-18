// SPDX-License-Identifier: Apache-2.0
//! `cas`: object store initialization, ingest, reads, verification, fsck
//! and recovery.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use noetaryn_store::platform::parallel::run_pool;
use noetaryn_store::{
    CasOptions, Digest, Encoding, LocalCas, ObjectRef, ObjectStore, PutOutcome, VerifyOutcome,
};
use serde_json::json;

use crate::*;

pub(crate) fn outcome(o: PutOutcome) -> &'static str {
    match o {
        PutOutcome::Stored => "stored",
        PutOutcome::Deduplicated => "deduplicated",
        PutOutcome::Repaired => "repaired",
    }
}

pub(crate) fn open_cas(root: &Path, drop_cache: bool) -> Res<Arc<LocalCas>> {
    Ok(Arc::new(LocalCas::open(root, CasOptions { drop_cache, ..CasOptions::default() })?))
}

pub(crate) fn cas_cmd(cmd: CasCmd) -> Res<u8> {
    match cmd {
        CasCmd::Init { root } => {
            LocalCas::init(&root, CasOptions::default())?;
            print(&json!({ "root": root.display().to_string(), "format_version": 1 }))?;
        }
        CasCmd::Put { root, files, jobs, drop_cache, zstd } => {
            let cas = open_cas(&root, drop_cache)?;
            let encoding = if zstd { Encoding::Zstd } else { Encoding::Raw };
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
                    let r = cas.put_file(path, encoding).map_err(|e| format!("{}: {e}", path.display()))?;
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
pub(crate) fn ingest_batch(cas: &LocalCas, batch: &[(String, PathBuf)], jobs: usize) -> Res<Vec<ObjectRef>> {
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
            let r = cas.put_file(path, Encoding::Raw).map_err(|e| format!("{}: {e}", path.display()))?;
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
