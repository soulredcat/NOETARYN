// SPDX-License-Identifier: Apache-2.0
//! Consistent snapshot backups, the backup manifest, and the verified object
//! transfer that backups and restores share. Tombstoned objects are never
//! copied.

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

use crate::catalog::{stream_cataloged_objects, Catalog, CatalogedObject};
use crate::error::CatalogError;
use crate::database::migrations::LATEST_VERSION;

const BACKUP_FORMAT: &str = "noetaryn.backup";
const BACKUP_FORMAT_VERSION: u32 = 1;
pub(super) const DUMP_FILE: &str = "catalog.pgdump";
const MANIFEST_FILE: &str = "BACKUP.json";
pub(super) const CAS_DIR: &str = "cas";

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

pub(super) fn fail(msg: impl Into<String>) -> CatalogError {
    CatalogError::Backup(msg.into())
}

pub(super) fn bulk_options() -> CasOptions {
    CasOptions { drop_cache: true, ..CasOptions::default() }
}

/// Transfers every cataloged representation without re-encoding. The
/// destination checks the physical identity recorded in the snapshot and the
/// logical identity of the object.
fn copy_object(source: &dyn ObjectStore, dest: &dyn ObjectStore, object: &CatalogedObject) -> Result<(), CatalogError> {
    if object.copies.is_empty() {
        return Err(CatalogError::RepresentationConflict(object.digest));
    }
    for rep in &object.copies {
        let mut reader = source.open_physical(&object.digest, rep.encoding)?;
        dest.put_physical(&mut reader, &object.digest, object.bytes, rep)?;
    }
    Ok(())
}

/// Copies every cataloged object that is not tombstoned; returns the count
/// and logical bytes copied.
pub(super) async fn copy_cataloged_objects(
    tx: &tokio_postgres::Transaction<'_>,
    source: Arc<dyn ObjectStore>,
    dest: Arc<dyn ObjectStore>,
    jobs: usize,
) -> Result<(u64, u64), CatalogError> {
    let totals = Arc::new(Mutex::new((0u64, 0u64)));
    let sink = Arc::clone(&totals);
    stream_cataloged_objects(tx, jobs, move |object| {
        if object.tombstoned {
            return Ok(());
        }
        copy_object(source.as_ref(), dest.as_ref(), &object)?;
        let mut t = sink.lock().unwrap_or_else(|e| e.into_inner());
        t.0 += 1;
        t.1 += object.bytes;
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
