// SPDX-License-Identifier: Apache-2.0
//! Current episodic access, observation ordering and durable revocation.

use std::io::Read;
use std::sync::Arc;

use noetaryn_store::{Digest, ObjectStore, VerifyOutcome};
use tokio_postgres::Row;

use crate::catalog::Catalog;
use crate::error::CatalogError;

use super::{episode_error, to_millis, EpisodeInfo};

const INFO_COLUMNS: &str = "manifest_sha256, record_sha256, checkpoint_manifest_sha256, checkpoint_sha256,
    created_at,last_turn_at,retain_until,reviewer,active,revoked_at IS NOT NULL,
    (SELECT o.logical_bytes FROM noetaryn.object o WHERE o.sha256=e.record_sha256)";

fn info(row: Row) -> Result<EpisodeInfo, CatalogError> {
    let digest = |idx: usize| Digest::parse_hex(row.get::<_, &str>(idx)).map_err(|e| episode_error(e.to_string()));
    let record_bytes = row.get::<_, Option<i64>>(10).and_then(|size| u64::try_from(size).ok())
        .filter(|size| *size > 0).ok_or_else(|| episode_error("invalid cataloged record size"))?;
    Ok(EpisodeInfo { manifest: digest(0)?, record: digest(1)?, record_bytes,
        checkpoint_manifest: digest(2)?, checkpoint: digest(3)?,
        created_unix_ms: to_millis(row.get(4))?, last_turn_unix_ms: to_millis(row.get(5))?,
        retain_until_unix_ms: to_millis(row.get(6))?, reviewer: row.get(7), active: row.get(8), revoked: row.get(9) })
}

impl Catalog {
    /// Audit metadata survives expiry or revocation; the transcript does not
    /// become available through this metadata operation.
    pub async fn episode_info(&self, manifest: &Digest) -> Result<EpisodeInfo, CatalogError> {
        let query = format!("SELECT {INFO_COLUMNS} FROM noetaryn.episode_access e WHERE manifest_sha256=$1");
        let row = self.client.query_opt(&query, &[&manifest.to_hex()]).await?
            .ok_or_else(|| episode_error("unknown approved episode"))?;
        info(row)
    }

    /// A bounded list of currently available episodes ordered by observation.
    pub async fn active_episodes(&self, limit: u32) -> Result<Vec<EpisodeInfo>, CatalogError> {
        if !(1..=10_000).contains(&limit) {
            return Err(episode_error("episode list limit must be in 1..=10000"));
        }
        let query = format!("SELECT {INFO_COLUMNS} FROM noetaryn.episode_access e WHERE active ORDER BY created_at,manifest_sha256 COLLATE \"C\" LIMIT $1");
        self.client.query(&query, &[&i64::from(limit)]).await?.into_iter().map(info).collect()
    }

    /// Irreversibly withdraw memory access without rewriting or deleting
    /// immutable lineage. A repeat withdrawal is idempotent.
    pub async fn revoke_episode(&mut self, manifest: &Digest, reviewer: &str, evidence: &str) -> Result<bool, CatalogError> {
        if reviewer.trim().is_empty() || evidence.trim().is_empty() {
            return Err(episode_error("episode revocation needs a reviewer and evidence"));
        }
        Ok(self.client.execute("INSERT INTO noetaryn.episode_revocation(manifest_sha256,reviewer,evidence)
            VALUES ($1,$2,$3) ON CONFLICT (manifest_sha256) DO NOTHING", &[&manifest.to_hex(),&reviewer,&evidence]).await? == 1)
    }

    /// Verify a record before opening its contents, and recheck the current
    /// access decision after verification. Only an active episode can open.
    pub async fn open_episode(&self, cas: Arc<dyn ObjectStore>, manifest: &Digest) -> Result<Box<dyn Read + Send>, CatalogError> {
        let entry = self.episode_info(manifest).await?;
        if !entry.active {
            return Err(episode_error("episode access has expired or been revoked"));
        }
        let store = Arc::clone(&cas);
        let digest = entry.record;
        let outcome = tokio::task::spawn_blocking(move || store.verify(&digest)).await??;
        if !matches!(outcome, VerifyOutcome::Valid { bytes } if bytes == entry.record_bytes) {
            return Err(episode_error("episode record failed integrity verification"));
        }
        if !self.episode_info(manifest).await?.active {
            return Err(episode_error("episode access ended during verification"));
        }
        Ok(cas.open(&digest)?)
    }
}
