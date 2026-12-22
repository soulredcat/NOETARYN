// SPDX-License-Identifier: Apache-2.0
//! Propagation of legal deletions to an existing backup. A backup keeps
//! `ERASURES.jsonl`: a header line, then one canonical JSON record per legal
//! deletion in strictly increasing digest order. Propagation merges the
//! catalog's tombstones into that list and replaces it atomically, so the
//! obligation is durable first; it then erases every listed object from the
//! backup's object store, which a repeated run finishes after an
//! interruption. Restores apply the list.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Lines, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_store::identity::canonical;
use noetaryn_store::platform::sys;
use noetaryn_store::{Digest, LocalCas};
use serde::{Deserialize, Serialize};
use tokio_postgres::IsolationLevel;

use crate::catalog::{erase_all, Catalog};
use crate::error::CatalogError;

use super::snapshot::{bulk_options, fail, read_backup_manifest, CAS_DIR};

const ERASURES_FILE: &str = "ERASURES.jsonl";
const ERASURES_FORMAT: &str = "noetaryn.backup-erasures";
const ERASURES_FORMAT_VERSION: u32 = 1;
/// Records per catalog round trip and per erasure or restore batch.
const BATCH: usize = 10_000;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    format: String,
    format_version: u32,
}

/// One legal deletion as a backup records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Erasure {
    pub sha256: Digest,
    pub decided_at_micros: u64,
    pub decided_by: String,
    pub reason: String,
}

impl Erasure {
    pub(super) fn decided_at(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_micros(self.decided_at_micros)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ErasureReport {
    /// Legal deletions the backup now records.
    pub erasures: u64,
    /// Files removed from the backup's object store.
    pub files_erased: u64,
}

/// Reads a backup's erasure list in order; a backup without one has none.
pub(super) struct ErasureList {
    lines: Option<Lines<BufReader<File>>>,
    last: Option<Digest>,
}

impl ErasureList {
    pub(super) fn open(backup_dir: &Path) -> Result<Self, CatalogError> {
        let file = match File::open(backup_dir.join(ERASURES_FILE)) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self { lines: None, last: None }),
            Err(e) => return Err(e.into()),
        };
        let mut lines = BufReader::new(file).lines();
        let first = lines.next().transpose()?.ok_or_else(|| fail(format!("{ERASURES_FILE} is empty")))?;
        let header: Header = canonical::from_canonical_slice(first.as_bytes()).map_err(|e| fail(format!("{ERASURES_FILE}: {e}")))?;
        if header.format != ERASURES_FORMAT || header.format_version != ERASURES_FORMAT_VERSION {
            return Err(fail(format!("unsupported erasure list {} v{}", header.format, header.format_version)));
        }
        Ok(Self { lines: Some(lines), last: None })
    }

    fn next_record(&mut self) -> Result<Option<Erasure>, CatalogError> {
        let Some(line) = self.lines.as_mut().and_then(Iterator::next).transpose()? else {
            return Ok(None);
        };
        let record: Erasure = canonical::from_canonical_slice(line.as_bytes()).map_err(|e| fail(format!("{ERASURES_FILE}: {e}")))?;
        if self.last.is_some_and(|last| last >= record.sha256) {
            return Err(fail(format!("{ERASURES_FILE} is not in strictly increasing digest order at {}", record.sha256)));
        }
        self.last = Some(record.sha256);
        Ok(Some(record))
    }

    /// The next records, at most one batch; empty at the end.
    pub(super) fn next_batch(&mut self) -> Result<Vec<Erasure>, CatalogError> {
        let mut batch = Vec::new();
        while batch.len() < BATCH {
            match self.next_record()? {
                Some(record) => batch.push(record),
                None => break,
            }
        }
        Ok(batch)
    }
}

fn write_line(out: &mut impl Write, value: &impl Serialize) -> Result<(), CatalogError> {
    out.write_all(&canonical::to_canonical_vec(value).map_err(|e| fail(e.to_string()))?)?;
    out.write_all(b"\n")?;
    Ok(())
}

/// Merges `catalog`'s tombstones into the erasure list of the backup in
/// `backup_dir`, then erases every listed object from the backup's store
/// with `jobs` workers.
pub async fn propagate_erasures(catalog: &mut Catalog, backup_dir: &Path, jobs: usize) -> Result<ErasureReport, CatalogError> {
    read_backup_manifest(backup_dir)?;
    let cas = Arc::new(LocalCas::open(backup_dir.join(CAS_DIR), bulk_options())?);
    let tmp = backup_dir.join(format!("{ERASURES_FILE}.tmp"));
    let mut out = BufWriter::new(File::create(&tmp)?);
    write_line(&mut out, &Header { format: ERASURES_FORMAT.to_owned(), format_version: ERASURES_FORMAT_VERSION })?;
    let mut existing = ErasureList::open(backup_dir)?;
    let mut pending = existing.next_record()?;
    let mut erasures = 0u64;

    let tx = catalog
        .client_mut()
        .build_transaction()
        .isolation_level(IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .await?;
    tx.batch_execute(
        "DECLARE noetaryn_tombstones NO SCROLL CURSOR FOR
         SELECT sha256, decided_at, decided_by, reason FROM noetaryn.tombstone ORDER BY sha256",
    )
    .await?;
    let fetch = format!("FETCH FORWARD {BATCH} FROM noetaryn_tombstones");
    loop {
        let rows = tx.query(fetch.as_str(), &[]).await?;
        if rows.is_empty() {
            break;
        }
        for row in &rows {
            let sha256 = Digest::parse_hex(row.get(0)).map_err(|e| fail(format!("tombstone digest: {e}")))?;
            let decided_at: SystemTime = row.get(1);
            let decided_at_micros = decided_at.duration_since(UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0);
            let record = Erasure { sha256, decided_at_micros, decided_by: row.get(2), reason: row.get(3) };
            // Earlier records come first; the catalog's record replaces an equal one.
            while let Some(listed) = pending.take_if(|p| p.sha256 <= record.sha256) {
                if listed.sha256 < record.sha256 {
                    write_line(&mut out, &listed)?;
                    erasures += 1;
                }
                pending = existing.next_record()?;
            }
            write_line(&mut out, &record)?;
            erasures += 1;
        }
    }
    tx.batch_execute("CLOSE noetaryn_tombstones").await?;
    tx.commit().await?;
    while let Some(listed) = pending {
        write_line(&mut out, &listed)?;
        erasures += 1;
        pending = existing.next_record()?;
    }
    let file = out.into_inner().map_err(io::IntoInnerError::into_error)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, backup_dir.join(ERASURES_FILE))?;
    sys::fsync_dir(backup_dir)?;

    let mut list = ErasureList::open(backup_dir)?;
    let mut files_erased = 0u64;
    loop {
        let digests: Vec<Digest> = list.next_batch()?.iter().map(|e| e.sha256).collect();
        if digests.is_empty() {
            return Ok(ErasureReport { erasures, files_erased });
        }
        let store = Arc::clone(&cas);
        files_erased += tokio::task::spawn_blocking(move || erase_all(store.as_ref(), &digests, jobs)).await??;
    }
}
