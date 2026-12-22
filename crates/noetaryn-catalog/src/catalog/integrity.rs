// SPDX-License-Identifier: Apache-2.0
//! Reference verification against the object store and orphan
//! reconciliation (report only, never deletion).

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use noetaryn_store::platform::parallel::run_pool;
use noetaryn_store::{
    CasError, Digest, LocalCas, ObjectStore, ScanEntry,
    VerifyOutcome,
};
use tokio_postgres::IsolationLevel;

use crate::error::CatalogError;

use super::*;
use super::representations::CatalogedObject;

/// Rows fetched per cursor round trip when streaming the object table.
const FETCH_ROWS: usize = 10_000;

impl Catalog {
    /// Checks that every cataloged object exists in the store with the
    /// recorded size (and, with [`Verification::Full`], the recorded digest).
    /// Streams the object table through a cursor; memory stays bounded.
    pub async fn verify_references(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        verification: Verification,
        jobs: usize,
    ) -> Result<IntegrityReport, CatalogError> {
        let tx = self
            .client
            .build_transaction()
            .isolation_level(IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .await?;
        let report = Arc::new(Mutex::new(IntegrityReport::default()));
        let sink = Arc::clone(&report);
        stream_cataloged_objects(&tx, jobs, move |object| {
            let (digest, expected) = (object.digest, object.bytes);
            if object.tombstoned {
                let present = cas.encoding(&digest)?.is_some();
                let mut r = sink.lock().unwrap_or_else(|e| e.into_inner());
                r.checked += 1;
                if present {
                    r.tombstoned_present += 1;
                    r.note(format!("{digest}: tombstoned but still stored"));
                } else {
                    r.tombstoned += 1;
                }
                return Ok(());
            }
            let found = match verification {
                Verification::Full => match cas.verify(&digest)? {
                    VerifyOutcome::Valid { bytes } => {
                        if object.representations_match(&cas.representations(&digest)?) {
                            Ok(bytes)
                        } else {
                            Err("representation mismatch")
                        }
                    }
                    VerifyOutcome::Missing => Err("missing"),
                    VerifyOutcome::Corrupt { .. } => Err("corrupt"),
                },
                Verification::PresenceAndSize => cas.size(&digest)?.ok_or("missing"),
            };
            let mut r = sink.lock().unwrap_or_else(|e| e.into_inner());
            r.checked += 1;
            match found {
                Ok(b) if b == expected => r.bytes += b,
                Ok(b) => {
                    r.size_mismatch += 1;
                    r.note(format!("{digest}: catalog {expected} bytes, store {b}"));
                }
                Err(kind) => {
                    if kind == "missing" {
                        r.missing += 1
                    } else {
                        r.corrupt += 1
                    }
                    r.note(format!("{digest}: {kind}"));
                }
            }
            Ok(())
        })
        .await?;
        tx.commit().await?;
        let report = report.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Ok(report)
    }

    /// Finds objects in a local store that no catalog record references.
    /// Orphans are reported, never deleted (storage contract v1 reconciles
    /// conservatively); objects younger than `grace` are counted separately
    /// because they may belong to a publication still in flight. Copies of
    /// tombstoned objects are erased, which finishes an interrupted legal
    /// deletion.
    pub async fn reconcile(&mut self, cas: Arc<LocalCas>, grace: Duration) -> Result<ReconcileReport, CatalogError> {
        let eraser = Arc::clone(&cas);
        let (send, mut recv) = tokio::sync::mpsc::channel::<Vec<(Digest, u64, SystemTime)>>(4);
        let scanner = tokio::task::spawn_blocking(move || -> Result<u64, CatalogError> {
            let mut strays = 0u64;
            let mut batch = Vec::with_capacity(FETCH_ROWS);
            let gone = || CasError::Io {
                op: "reconcile",
                path: cas.root().to_path_buf(),
                source: std::io::Error::other("catalog side stopped"),
            };
            cas.scan(|entry| {
                match entry {
                    ScanEntry::Object { digest, bytes, modified, .. } => {
                        batch.push((digest, bytes, modified));
                        if batch.len() == FETCH_ROWS {
                            send.blocking_send(std::mem::take(&mut batch)).map_err(|_| gone())?;
                        }
                    }
                    ScanEntry::Stray(_) => strays += 1,
                }
                Ok(())
            })?;
            if !batch.is_empty() {
                send.blocking_send(batch).map_err(|_| gone())?;
            }
            Ok(strays)
        });
        let mut report = ReconcileReport::default();
        let now = SystemTime::now();
        while let Some(batch) = recv.recv().await {
            report.scanned += batch.len() as u64;
            let shas: Vec<String> = batch.iter().map(|(d, _, _)| d.to_hex()).collect();
            let rows = self
                .client
                .query(
                    "SELECT u.i, EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = u.sha)
                     FROM unnest($1::text[]) WITH ORDINALITY AS u(sha, i)
                     WHERE NOT EXISTS (SELECT 1 FROM noetaryn.object o WHERE o.sha256 = u.sha)
                        OR EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = u.sha)",
                    &[&shas],
                )
                .await?;
            let mut erase = Vec::new();
            for row in rows {
                let (digest, bytes, modified) = batch[(row.get::<_, i64>(0) - 1) as usize];
                if row.get::<_, bool>(1) {
                    erase.push(digest);
                    continue;
                }
                let age = now.duration_since(modified).unwrap_or_default();
                if age >= grace {
                    report.orphans += 1;
                    report.orphan_bytes += bytes;
                    if report.samples.len() < SAMPLE_LIMIT {
                        report.samples.push(digest.to_hex());
                    }
                } else {
                    report.recent_unreferenced += 1;
                }
            }
            if !erase.is_empty() {
                erase.dedup();
                let store = Arc::clone(&eraser);
                report.tombstoned_erased += tokio::task::spawn_blocking(move || erase_all(store.as_ref(), &erase, 1)).await??;
            }
        }
        report.strays = scanner.await??;
        Ok(report)
    }
}

pub(super) fn verify_objects(
    cas: &dyn ObjectStore,
    refs: &[(Digest, u64)],
    verification: Verification,
    jobs: usize,
) -> Result<(), CatalogError> {
    run_pool(
        jobs,
        |emit| {
            for r in refs {
                if !emit(*r) {
                    break;
                }
            }
            Ok(())
        },
        |(digest, expected)| {
            let actual = match verification {
                Verification::Full => match cas.verify(&digest)? {
                    VerifyOutcome::Valid { bytes } => bytes,
                    VerifyOutcome::Missing => return Err(CatalogError::MissingObject(digest)),
                    VerifyOutcome::Corrupt { .. } => return Err(CatalogError::CorruptObject(digest)),
                },
                Verification::PresenceAndSize => cas.size(&digest)?.ok_or(CatalogError::MissingObject(digest))?,
            };
            if actual != expected {
                return Err(CatalogError::SizeConflict { digest, expected, actual });
            }
            Ok(())
        },
    )
}

/// Streams every cataloged object and its representations, as seen by
/// `tx`'s snapshot, through a server-side cursor into `jobs` blocking workers.
/// Memory stays bounded by the fetch size, whatever the catalog size.
pub(crate) async fn stream_cataloged_objects<W>(
    tx: &tokio_postgres::Transaction<'_>,
    jobs: usize,
    work: W,
) -> Result<(), CatalogError>
where
    W: Fn(CatalogedObject) -> Result<(), CatalogError> + Send + Sync + 'static,
{
    tx.batch_execute(
        "DECLARE noetaryn_objects NO SCROLL CURSOR FOR
         SELECT o.sha256, o.logical_bytes, p.encodings, p.digests, p.sizes, p.keys, p.versions,
                EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = o.sha256)
         FROM noetaryn.object o CROSS JOIN LATERAL (
           SELECT array_agg(encoding ORDER BY storage_key) AS encodings,
                  array_agg(physical_sha256 ORDER BY storage_key) AS digests,
                  array_agg(physical_bytes ORDER BY storage_key) AS sizes,
                  array_agg(storage_key ORDER BY storage_key) AS keys,
                  array_agg(format_version ORDER BY storage_key) AS versions
           FROM noetaryn.representation WHERE logical_sha256 = o.sha256
         ) p"
    ).await?;
    let (send, mut recv) = tokio::sync::mpsc::channel::<Vec<CatalogedObject>>(4);
    let worker = tokio::task::spawn_blocking(move || {
        run_pool(
            jobs,
            |emit| {
                while let Some(batch) = recv.blocking_recv() {
                    for item in batch {
                        if !emit(item) {
                            return Ok(());
                        }
                    }
                }
                Ok(())
            },
            work,
        )
    });
    let fetch = format!("FETCH FORWARD {FETCH_ROWS} FROM noetaryn_objects");
    loop {
        let rows = tx.query(fetch.as_str(), &[]).await?;
        if rows.is_empty() {
            break;
        }
        let batch = rows
            .iter()
            .map(CatalogedObject::from_row)
            .collect::<Result<Vec<_>, CatalogError>>()?;
        if send.send(batch).await.is_err() {
            break; // a worker failed; its error is returned below
        }
    }
    drop(send);
    worker.await??;
    tx.batch_execute("CLOSE noetaryn_objects").await?;
    Ok(())
}
