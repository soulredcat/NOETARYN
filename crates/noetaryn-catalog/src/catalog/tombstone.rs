// SPDX-License-Identifier: Apache-2.0
//! Tombstones for legal deletion (catalog migration 0006). The catalog first
//! records the decision, under a share lock that waits for intake and
//! publication in flight and holds back new ones until it commits; only then
//! does the object store erase every copy. Reconciliation finishes an erasure
//! that was interrupted between the two steps. The database refuses every new
//! provenance, representation and manifest entry of a tombstoned object, so
//! publication and intake need no check of their own.

use std::sync::{Arc, Mutex};

use noetaryn_store::platform::parallel::run_pool;
use noetaryn_store::{Digest, ObjectStore};

use crate::error::CatalogError;

use super::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct TombstoneReport {
    /// Tombstones written by this call.
    pub recorded: u64,
    /// Objects that were already tombstoned; their erasure is repeated.
    pub already_recorded: u64,
    /// Files removed from the object store.
    pub files_erased: u64,
}

/// Erases every copy of `digests` from `cas` with `jobs` workers; returns
/// the files removed.
pub(crate) fn erase_all(cas: &dyn ObjectStore, digests: &[Digest], jobs: usize) -> Result<u64, CatalogError> {
    let removed = Mutex::new(0u64);
    run_pool(
        jobs,
        |emit| {
            for d in digests {
                if !emit(*d) {
                    break;
                }
            }
            Ok::<_, CatalogError>(())
        },
        |digest: Digest| {
            let n = cas.erase(&digest)?;
            *removed.lock().unwrap_or_else(|e| e.into_inner()) += n;
            Ok(())
        },
    )?;
    Ok(removed.into_inner().unwrap_or_else(|e| e.into_inner()))
}

impl Catalog {
    /// Records a legal deletion of every object in `digests`, then erases
    /// all their copies from `cas`. Each object must be cataloged, have a
    /// withdrawn rights record, and have no source that is still approved or
    /// pending. The batch is recorded atomically; repeating a call finishes an
    /// interrupted erasure.
    pub async fn tombstone(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        digests: &[Digest],
        reason: &str,
        decided_by: &str,
        jobs: usize,
    ) -> Result<TombstoneReport, CatalogError> {
        let mut digests = digests.to_vec();
        digests.sort_unstable();
        digests.dedup();
        let shas = hexes(&digests);
        let tx = self.client.transaction().await?;
        tx.batch_execute("LOCK TABLE noetaryn.provenance, noetaryn.representation, noetaryn.manifest_object IN SHARE MODE")
            .await?;
        let unknown = tx
            .query_opt(
                "SELECT s FROM unnest($1::text[]) AS s WHERE NOT EXISTS (SELECT 1 FROM noetaryn.object o WHERE o.sha256 = s) LIMIT 1",
                &[&shas],
            )
            .await?;
        if let Some(row) = unknown {
            return Err(CatalogError::TombstoneRefused(format!("object {} is not cataloged", row.get::<_, &str>(0))));
        }
        // The insert trigger checks the rights basis of each row (NTT01).
        let recorded = tx
            .execute(
                "INSERT INTO noetaryn.tombstone (sha256, provenance_id, decided_by, reason)
                 SELECT s, (SELECT min(r.provenance_id) FROM noetaryn.provenance_rights r
                            WHERE r.object_sha256 = s AND r.rights_status = 'withdrawn'), $2, $3
                 FROM unnest($1::text[]) AS s
                 WHERE NOT EXISTS (SELECT 1 FROM noetaryn.tombstone t WHERE t.sha256 = s)",
                &[&shas, &decided_by, &reason],
            )
            .await?;
        tx.commit().await?;
        let files_erased = tokio::task::spawn_blocking(move || erase_all(cas.as_ref(), &digests, jobs)).await??;
        Ok(TombstoneReport { recorded, already_recorded: shas.len() as u64 - recorded, files_erased })
    }
}
