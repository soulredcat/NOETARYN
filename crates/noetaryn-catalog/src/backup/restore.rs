// SPDX-License-Identifier: Apache-2.0
//! Non-destructive restores into an empty database and a new object store.
//! The restored catalog is migrated forward, legal deletions recorded with
//! the backup are applied to it before any object is copied, and tombstoned
//! objects are never copied.

use std::ffi::OsString;
use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use noetaryn_store::{CasOptions, LocalCas, ObjectStore};
use serde::Serialize;
use tokio_postgres::IsolationLevel;

use crate::catalog::Catalog;
use crate::database::connection::ConnectionSpec;
use crate::error::CatalogError;

use super::erasures::{Erasure, ErasureList};
use super::snapshot::{bulk_options, copy_cataloged_objects, fail, read_backup_manifest, CAS_DIR, DUMP_FILE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RestoreReport {
    /// Schema version of the restored catalog after forward migration.
    pub schema_version: u32,
    pub objects: u64,
    pub object_bytes: u64,
    /// Legal deletions recorded with the backup (`ERASURES.jsonl`) that the
    /// restored dump did not know yet; their objects are not restored.
    pub erasures_applied: u64,
}

/// Restores a backup into an empty database and a new local CAS root.
pub async fn restore(
    backup_dir: &Path,
    target: &ConnectionSpec,
    target_cas_root: &Path,
    jobs: usize,
) -> Result<RestoreReport, CatalogError> {
    let manifest = read_backup_manifest(backup_dir)?;
    let mut catalog = Catalog::connect(target).await?;
    let occupied: bool = catalog
        .client()
        .query_one("SELECT to_regnamespace('noetaryn') IS NOT NULL", &[])
        .await?
        .get(0);
    if occupied {
        return Err(fail(format!("{} already has a noetaryn schema; restore only into an empty database", target.describe())));
    }
    let args: Vec<OsString> = vec![
        "--exit-on-error".into(),
        "--single-transaction".into(),
        "--no-owner".into(),
        "--no-privileges".into(),
        format!("--dbname={}", target.dbname()).into(),
        backup_dir.join(DUMP_FILE).into_os_string(),
    ];
    let restore_spec = target.clone();
    tokio::task::spawn_blocking(move || restore_spec.run_tool("pg_restore", &args)).await??;
    let restored_version = catalog.schema_version().await?;
    if restored_version != manifest.schema_version {
        return Err(fail(format!("restored schema version {restored_version}, backup recorded {}", manifest.schema_version)));
    }
    let schema_version = catalog.migrate().await?.after;
    let (erasures_applied, erased_bytes) = apply_erasures(&mut catalog, backup_dir).await?;

    let source: Arc<dyn ObjectStore> = Arc::new(LocalCas::open(backup_dir.join(CAS_DIR), bulk_options())?);
    let dest: Arc<dyn ObjectStore> = Arc::new(LocalCas::init(target_cas_root, CasOptions::default())?);
    let tx = catalog
        .client_mut()
        .build_transaction()
        .isolation_level(IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .await?;
    let (objects, object_bytes) = copy_cataloged_objects(&tx, source, dest, jobs).await?;
    tx.commit().await?;
    let expected = (manifest.object_count.saturating_sub(erasures_applied), manifest.object_bytes.saturating_sub(erased_bytes));
    if (objects, object_bytes) != expected {
        return Err(fail(format!(
            "restored {objects} objects / {object_bytes} bytes, expected {} / {} from the backup and its erasures",
            expected.0, expected.1
        )));
    }
    Ok(RestoreReport { schema_version, objects, object_bytes, erasures_applied })
}

/// Records each legal deletion listed with the backup that the restored
/// catalog does not know yet: every source of the object that is still
/// approved or pending is withdrawn (a withdrawn source record is added when
/// none exists), then the tombstone is written with its original decision.
/// Returns the objects newly tombstoned and their logical bytes, which the
/// backup counted but the restore does not copy.
async fn apply_erasures(catalog: &mut Catalog, backup_dir: &Path) -> Result<(u64, u64), CatalogError> {
    let mut list = ErasureList::open(backup_dir)?;
    let (mut objects, mut bytes) = (0u64, 0u64);
    loop {
        let batch = list.next_batch()?;
        if batch.is_empty() {
            return Ok((objects, bytes));
        }
        let shas: Vec<String> = batch.iter().map(|e| e.sha256.to_hex()).collect();
        let at: Vec<SystemTime> = batch.iter().map(Erasure::decided_at).collect();
        let by: Vec<&str> = batch.iter().map(|e| e.decided_by.as_str()).collect();
        let why: Vec<&str> = batch.iter().map(|e| e.reason.as_str()).collect();
        let tx = catalog.client_mut().transaction().await?;
        tx.batch_execute("CREATE TEMP TABLE erasure_batch (s text PRIMARY KEY, at timestamptz, by_name text, why text, b bigint) ON COMMIT DROP")
            .await?;
        tx.execute(
            "INSERT INTO erasure_batch
             SELECT i.s, i.at, i.by_name, i.why, o.logical_bytes
             FROM unnest($1::text[], $2::timestamptz[], $3::text[], $4::text[]) AS i(s, at, by_name, why)
             JOIN noetaryn.object o ON o.sha256 = i.s
             WHERE NOT EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = i.s)",
            &[&shas, &at, &by, &why],
        )
        .await?;
        tx.batch_execute(
            "ANALYZE erasure_batch;
             INSERT INTO noetaryn.rights_decision (provenance_id, rights_status, rights_evidence, reviewer)
               SELECT r.provenance_id, 'withdrawn', 'legal deletion recorded with the backup: ' || e.why, e.by_name
               FROM erasure_batch e JOIN noetaryn.provenance_rights r ON r.object_sha256 = e.s
               WHERE r.rights_status NOT IN ('withdrawn', 'rejected');
             INSERT INTO noetaryn.provenance
               (object_sha256, source_id, acquired_at, rights_status, rights_evidence, transform_version, reviewer)
               SELECT e.s, 'noetaryn:legal-deletion', e.at, 'withdrawn', e.why, 'noetaryn-catalog/restore', e.by_name
               FROM erasure_batch e WHERE NOT EXISTS (
                 SELECT 1 FROM noetaryn.provenance_rights r WHERE r.object_sha256 = e.s AND r.rights_status = 'withdrawn');
             INSERT INTO noetaryn.tombstone (sha256, provenance_id, decided_at, decided_by, reason)
               SELECT e.s, (SELECT min(r.provenance_id) FROM noetaryn.provenance_rights r
                            WHERE r.object_sha256 = e.s AND r.rights_status = 'withdrawn'), e.at, e.by_name, e.why
               FROM erasure_batch e;",
        )
        .await?;
        let row = tx.query_one("SELECT count(*), coalesce(sum(b), 0)::bigint FROM erasure_batch", &[]).await?;
        tx.commit().await?;
        objects += row.get::<_, i64>(0) as u64;
        bytes += row.get::<_, i64>(1) as u64;
    }
}
