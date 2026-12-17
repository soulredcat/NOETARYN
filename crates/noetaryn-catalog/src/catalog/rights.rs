// SPDX-License-Identifier: Apache-2.0
//! Object registration, provenance records and rights decisions.

use std::sync::Arc;

use noetaryn_store::{
    Digest, ManifestKind, ObjectStore,
    VerifyOutcome,
};

use crate::error::CatalogError;

use super::*;

impl Catalog {
    /// Verifies an object in the store and records it (needed before
    /// provenance can reference it). Idempotent.
    pub async fn register_object(&mut self, cas: Arc<dyn ObjectStore>, digest: Digest) -> Result<u64, CatalogError> {
        let store = Arc::clone(&cas);
        let bytes = tokio::task::spawn_blocking(move || match store.verify(&digest)? {
            VerifyOutcome::Valid { bytes } => Ok(bytes),
            VerifyOutcome::Missing => Err(CatalogError::MissingObject(digest)),
            VerifyOutcome::Corrupt { .. } => Err(CatalogError::CorruptObject(digest)),
        })
        .await??;
        let (hex, b, key) = (digest.to_hex(), to_i64(bytes)?, cas.storage_key(&digest));
        let tx = self.client.transaction().await?;
        tx.execute(
            "INSERT INTO noetaryn.object (sha256, logical_bytes) VALUES ($1, $2) ON CONFLICT (sha256) DO NOTHING",
            &[&hex, &b],
        )
        .await?;
        let recorded: i64 = tx.query_one("SELECT logical_bytes FROM noetaryn.object WHERE sha256 = $1", &[&hex]).await?.get(0);
        if recorded != b {
            return Err(CatalogError::SizeConflict { digest, expected: recorded as u64, actual: bytes });
        }
        tx.execute(
            "INSERT INTO noetaryn.representation
               (logical_sha256, physical_sha256, encoding, physical_bytes, storage_key, format_version)
             VALUES ($1, $1, 'raw', $2, $3, 1) ON CONFLICT DO NOTHING",
            &[&hex, &b, &key],
        )
        .await?;
        tx.commit().await?;
        Ok(bytes)
    }

    /// The first provenance record of `object` from `source_id`, if any.
    pub async fn provenance_id(&mut self, object: &Digest, source_id: &str) -> Result<Option<i64>, CatalogError> {
        let row = self
            .client
            .query_opt(
                "SELECT id FROM noetaryn.provenance WHERE object_sha256 = $1 AND source_id = $2 ORDER BY id LIMIT 1",
                &[&object.to_hex(), &source_id],
            )
            .await?;
        Ok(row.map(|r| r.get(0)))
    }

    pub async fn record_provenance(&mut self, rec: &ProvenanceRecord) -> Result<i64, CatalogError> {
        let row = self
            .client
            .query_one(
                "INSERT INTO noetaryn.provenance
                   (object_sha256, source_id, acquired_at, rights_status, rights_evidence, transform_version, reviewer)
                 VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id",
                &[
                    &rec.object.to_hex(),
                    &rec.source_id,
                    &rec.acquired_at,
                    &rec.rights_status.as_str(),
                    &rec.rights_evidence,
                    &rec.transform_version,
                    &rec.reviewer,
                ],
            )
            .await?;
        Ok(row.get(0))
    }

    /// Appends a rights decision; earlier decisions are kept as history.
    pub async fn decide_rights(
        &mut self,
        provenance_id: i64,
        status: RightsStatus,
        evidence: &str,
        reviewer: &str,
    ) -> Result<i64, CatalogError> {
        let row = self
            .client
            .query_one(
                "INSERT INTO noetaryn.rights_decision (provenance_id, rights_status, rights_evidence, reviewer)
                 VALUES ($1, $2, $3, $4) RETURNING id",
                &[&provenance_id, &status.as_str(), &evidence, &reviewer],
            )
            .await?;
        Ok(row.get(0))
    }

    pub async fn object_admitted(&self, digest: &Digest) -> Result<bool, CatalogError> {
        Ok(self.client.query_one("SELECT noetaryn.object_admitted($1)", &[&digest.to_hex()]).await?.get(0))
    }

    pub async fn manifest(&self, digest: &Digest) -> Result<Option<CatalogManifest>, CatalogError> {
        let hex = digest.to_hex();
        let Some(row) = self
            .client
            .query_opt("SELECT kind, format_version FROM noetaryn.manifest WHERE sha256 = $1", &[&hex])
            .await?
        else {
            return Ok(None);
        };
        let kind: ManifestKind = row.get::<_, &str>(0).parse()?;
        let parents = self
            .client
            .query("SELECT parent_sha256 FROM noetaryn.manifest_parent WHERE child_sha256 = $1 ORDER BY parent_sha256", &[&hex])
            .await?
            .iter()
            .map(|r| parse_digest(r.get(0)))
            .collect::<Result<_, _>>()?;
        let objects = self
            .client
            .query("SELECT role, object_sha256 FROM noetaryn.manifest_object WHERE manifest_sha256 = $1 ORDER BY ordinal", &[&hex])
            .await?
            .iter()
            .map(|r| Ok((r.get::<_, String>(0), parse_digest(r.get(1))?)))
            .collect::<Result<_, CatalogError>>()?;
        Ok(Some(CatalogManifest { digest: *digest, kind, format_version: row.get::<_, i32>(1) as u32, parents, objects }))
    }
}
