// SPDX-License-Identifier: Apache-2.0
//! Consistent backups and non-destructive restores.
//!
//! A backup is taken at one catalog snapshot: a read-only REPEATABLE READ
//! transaction exports its snapshot, `pg_dump --snapshot` dumps exactly that
//! state, and the object list streamed from the same transaction drives a
//! verified copy of every referenced object into a fresh CAS. Layout:
//!
//! ```text
//! <backup>/catalog.pgdump   pg_dump custom format, schema noetaryn only
//! <backup>/cas/             LocalCas with every cataloged object
//! <backup>/BACKUP.json      canonical manifest: dump digest, counts, versions
//! ```
//!
//! Restore refuses targets that already contain a catalog, checks the dump
//! digest, restores in one transaction and re-verifies every copied object.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_store::identity::canonical;
use noetaryn_store::platform::sys;
use noetaryn_store::{CasOptions, Digest, LocalCas, ObjectStore};
use serde::{Deserialize, Serialize};
use tokio_postgres::IsolationLevel;

use crate::catalog::{stream_cataloged_objects, Catalog};
use crate::database::connection::ConnectionSpec;
use crate::error::CatalogError;
use crate::database::migrations::LATEST_VERSION;

pub const BACKUP_FORMAT: &str = "noetaryn.backup";
pub const BACKUP_FORMAT_VERSION: u32 = 1;
const DUMP_FILE: &str = "catalog.pgdump";
const MANIFEST_FILE: &str = "BACKUP.json";
const CAS_DIR: &str = "cas";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackupManifest {
    pub format: String,
    pub format_version: u32,
    pub schema_version: u32,
    pub created_unix: u64,
    pub catalog_dump_sha256: Digest,
    pub catalog_dump_bytes: u64,
    pub object_count: u64,
    pub object_bytes: u64,
    pub pg_dump_version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RestoreReport {
    pub schema_version: u32,
    pub objects: u64,
    pub object_bytes: u64,
}

fn fail(msg: impl Into<String>) -> CatalogError {
    CatalogError::Backup(msg.into())
}

fn bulk_options() -> CasOptions {
    CasOptions { drop_cache: true, ..CasOptions::default() }
}

/// Copies one object with verification on both ends: the source reader fails
/// at EOF on a digest mismatch and the destination recomputes the digest.
fn copy_object(source: &dyn ObjectStore, dest: &dyn ObjectStore, digest: Digest, bytes: u64) -> Result<(), CatalogError> {
    let mut reader = source.open(&digest).map_err(|e| match e {
        noetaryn_store::CasError::NotFound(d) => CatalogError::MissingObject(d),
        other => other.into(),
    })?;
    let receipt = dest.put(&mut reader)?;
    if receipt.digest != digest || receipt.bytes != bytes {
        return Err(fail(format!("copy of {digest} produced {} ({} bytes)", receipt.digest, receipt.bytes)));
    }
    Ok(())
}

async fn copy_cataloged_objects(
    tx: &tokio_postgres::Transaction<'_>,
    source: Arc<dyn ObjectStore>,
    dest: Arc<dyn ObjectStore>,
    jobs: usize,
) -> Result<(u64, u64), CatalogError> {
    let totals = Arc::new(Mutex::new((0u64, 0u64)));
    let sink = Arc::clone(&totals);
    stream_cataloged_objects(tx, jobs, move |(digest, bytes)| {
        copy_object(source.as_ref(), dest.as_ref(), digest, bytes)?;
        let mut t = sink.lock().unwrap_or_else(|e| e.into_inner());
        t.0 += 1;
        t.1 += bytes;
        Ok(())
    })
    .await?;
    let t = *totals.lock().unwrap_or_else(|e| e.into_inner());
    Ok(t)
}

fn fsync_file(path: &Path) -> Result<(), CatalogError> {
    File::open(path)?.sync_all()?;
    Ok(())
}

/// Writes a consistent backup of `catalog` and the objects it references
/// into the new directory `out` (which must not exist).
pub async fn backup(
    catalog: &mut Catalog,
    source: Arc<dyn ObjectStore>,
    out: &Path,
    jobs: usize,
) -> Result<BackupManifest, CatalogError> {
    let schema_version = catalog.schema_version().await?;
    if schema_version != LATEST_VERSION {
        return Err(CatalogError::SchemaOutdated { found: schema_version, required: LATEST_VERSION });
    }
    fs::create_dir(out).map_err(|e| fail(format!("cannot create {}: {e} (backups are never overwritten)", out.display())))?;
    // A catalog dump carries provenance and rights evidence: owner-only access.
    fs::set_permissions(out, fs::Permissions::from_mode(0o700))?;
    let spec = catalog.spec().clone();
    let dump_path = out.join(DUMP_FILE);
    let dest: Arc<dyn ObjectStore> = Arc::new(LocalCas::init(out.join(CAS_DIR), bulk_options())?);

    let tx = catalog
        .client_mut()
        .build_transaction()
        .isolation_level(IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .await?;
    let snapshot: String = tx.query_one("SELECT pg_export_snapshot()", &[]).await?.get(0);
    let args: Vec<OsString> = vec![
        "--format=custom".into(),
        "--schema=noetaryn".into(),
        "--no-owner".into(),
        "--no-privileges".into(),
        format!("--snapshot={snapshot}").into(),
        format!("--dbname={}", spec.dbname()).into(),
        "--file".into(),
        dump_path.clone().into_os_string(),
    ];
    let dump_spec = spec.clone();
    tokio::task::spawn_blocking(move || dump_spec.run_tool("pg_dump", &args)).await??;
    let (object_count, object_bytes) = copy_cataloged_objects(&tx, source, dest, jobs).await?;
    tx.commit().await?;

    let version_spec = spec.clone();
    let version = tokio::task::spawn_blocking(move || version_spec.run_tool("pg_dump", &["--version".into()])).await??;
    fsync_file(&dump_path)?;
    let (dump_digest, dump_bytes) = Digest::of_reader(&mut File::open(&dump_path)?, 1 << 20)?;
    let manifest = BackupManifest {
        format: BACKUP_FORMAT.to_owned(),
        format_version: BACKUP_FORMAT_VERSION,
        schema_version,
        created_unix: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        catalog_dump_sha256: dump_digest,
        catalog_dump_bytes: dump_bytes,
        object_count,
        object_bytes,
        pg_dump_version: String::from_utf8_lossy(&version.stdout).trim().to_owned(),
    };
    let bytes = canonical::to_canonical_vec(&manifest).map_err(|e| fail(e.to_string()))?;
    let manifest_path = out.join(MANIFEST_FILE);
    let mut f = File::create_new(&manifest_path)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    sys::fsync_dir(out)?;
    Ok(manifest)
}

/// Reads and validates `BACKUP.json` and the dump digest.
pub fn read_backup_manifest(backup_dir: &Path) -> Result<BackupManifest, CatalogError> {
    let raw = fs::read(backup_dir.join(MANIFEST_FILE))?;
    let manifest: BackupManifest = canonical::from_canonical_slice(&raw).map_err(|e| fail(format!("{MANIFEST_FILE}: {e}")))?;
    if manifest.format != BACKUP_FORMAT || manifest.format_version != BACKUP_FORMAT_VERSION {
        return Err(fail(format!("unsupported backup format {} v{}", manifest.format, manifest.format_version)));
    }
    let (digest, bytes) = Digest::of_reader(&mut File::open(backup_dir.join(DUMP_FILE))?, 1 << 20)?;
    if digest != manifest.catalog_dump_sha256 || bytes != manifest.catalog_dump_bytes {
        return Err(fail("catalog dump does not match its recorded SHA-256; refusing to restore"));
    }
    Ok(manifest)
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
    if objects != manifest.object_count || object_bytes != manifest.object_bytes {
        return Err(fail(format!(
            "restored {objects} objects / {object_bytes} bytes, backup recorded {} / {}",
            manifest.object_count, manifest.object_bytes
        )));
    }
    let schema_version = catalog.schema_version().await?;
    if schema_version != manifest.schema_version {
        return Err(fail(format!("restored schema version {schema_version}, backup recorded {}", manifest.schema_version)));
    }
    Ok(RestoreReport { schema_version, objects, object_bytes })
}
