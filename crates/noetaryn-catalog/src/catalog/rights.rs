// SPDX-License-Identifier: Apache-2.0
//! Object registration, provenance records and rights decisions.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use noetaryn_store::{
    Digest, ManifestKind, ObjectStore,
    VerifyOutcome,
};
use tokio_postgres::GenericClient;

use crate::error::CatalogError;

use super::*;
use super::representations;

/// Check a bounded set of corpus lineages in one query. Shared by training
/// admission and by reviewed-memory access to explicitly referenced dataset objects.
pub(super) async fn admitted_manifests(client: &impl GenericClient, roots: &[String]) -> Result<BTreeSet<String>, CatalogError> {
    if roots.is_empty() {
        return Ok(BTreeSet::new());
    }
    let rows = client.query(
        "WITH RECURSIVE lineage(root,sha) AS (
           SELECT r,r FROM unnest($1::text[]) AS r
           UNION
           SELECT l.root,link.sha FROM lineage l CROSS JOIN LATERAL (
             SELECT parent_sha256 AS sha FROM noetaryn.manifest_parent WHERE child_sha256 = l.sha
             UNION ALL
             SELECT object_sha256 AS sha FROM noetaryn.manifest_object
               WHERE manifest_sha256 = l.sha AND role = $2
           ) link
         )
         SELECT r FROM unnest($1::text[]) AS r WHERE NOT EXISTS (
           SELECT 1 FROM lineage l LEFT JOIN noetaryn.manifest m ON m.sha256=l.sha
             WHERE l.root=r AND (m.sha256 IS NULL OR m.kind NOT IN ('dataset', 'tokenizer', 'tokens'))
         ) AND NOT EXISTS (
           SELECT 1 FROM lineage l JOIN noetaryn.manifest_object o ON o.manifest_sha256=l.sha
             WHERE l.root=r AND o.role <> $2 AND NOT noetaryn.object_admitted(o.object_sha256)
         )",
        &[&roots, &noetaryn_store::manifest::SEGMENT_ROLE],
    ).await?;
    Ok(rows.into_iter().map(|r| r.get(0)).collect())
}

impl Catalog {
    /// Verifies an object in the store and records it (needed before
    /// provenance can reference it). Idempotent.
    pub async fn register_object(&mut self, cas: Arc<dyn ObjectStore>, digest: Digest) -> Result<u64, CatalogError> {
        let store = Arc::clone(&cas);
        let (bytes, reps) = tokio::task::spawn_blocking(move || match store.verify(&digest)? {
            VerifyOutcome::Valid { bytes } => Ok((bytes, store.representations(&digest)?)),
            VerifyOutcome::Missing => Err(CatalogError::MissingObject(digest)),
            VerifyOutcome::Corrupt { .. } => Err(CatalogError::CorruptObject(digest)),
        })
        .await??;
        let (hex, b) = (digest.to_hex(), to_i64(bytes)?);
        if reps.is_empty() {
            return Err(CatalogError::MissingObject(digest));
        }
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
        representations::record(&tx, BTreeMap::from([(digest, reps)])).await?;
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

    /// Serialize repeat submissions of the same immutable intake record.
    /// New rights decisions remain append-only and are never reset on retry.
    pub async fn ensure_provenance(&mut self, rec: &ProvenanceRecord) -> Result<i64, CatalogError> {
        let tx = self.client.transaction().await?;
        let hex = rec.object.to_hex();
        tx.query_one("SELECT pg_advisory_xact_lock(hashtextextended($1, 1))", &[&hex]).await?;
        let row = tx.query_one(
            "WITH existing AS (
               SELECT id FROM noetaryn.provenance
               WHERE object_sha256=$1 AND source_id=$2 AND acquired_at=$3 AND rights_status=$4
                 AND rights_evidence=$5 AND transform_version=$6 AND reviewer IS NOT DISTINCT FROM $7
               ORDER BY id LIMIT 1
             ), added AS (
               INSERT INTO noetaryn.provenance
                 (object_sha256, source_id, acquired_at, rights_status, rights_evidence, transform_version, reviewer)
               SELECT $1,$2,$3,$4,$5,$6,$7 WHERE NOT EXISTS (SELECT 1 FROM existing)
               RETURNING id
             ) SELECT id FROM existing UNION ALL SELECT id FROM added",
            &[&hex, &rec.source_id, &rec.acquired_at, &rec.rights_status.as_str(), &rec.rights_evidence,
              &rec.transform_version, &rec.reviewer],
        ).await?;
        tx.commit().await?;
        Ok(row.get(0))
    }

    /// Require a positive review of this specific intake record, plus
    /// admission of the whole object across every known source.
    pub async fn reviewed(&self, rec: &ProvenanceRecord) -> Result<bool, CatalogError> {
        let row = self.client.query_one(
            "SELECT noetaryn.object_admitted($1) AND EXISTS (
               SELECT 1 FROM noetaryn.provenance p
               JOIN LATERAL (
                 SELECT * FROM noetaryn.rights_decision WHERE provenance_id=p.id ORDER BY id DESC LIMIT 1
               ) d ON true
               WHERE p.object_sha256=$1 AND p.source_id=$2 AND p.acquired_at=$3
                 AND p.rights_evidence=$4 AND p.transform_version=$5 AND d.rights_status='approved'
                 AND length(btrim(d.reviewer))>0 AND length(btrim(d.rights_evidence))>0
             )",
            &[&rec.object.to_hex(), &rec.source_id, &rec.acquired_at, &rec.rights_evidence, &rec.transform_version],
        ).await?;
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

    /// Current admission of a published data, tokenizer or token manifest.
    /// Every ancestor and segment is traversed, and every leaf must have
    /// approved current rights. A withdrawal therefore blocks descendants
    /// even when their own inherited provenance has not changed.
    pub async fn manifest_admitted(&self, digest: &Digest) -> Result<bool, CatalogError> {
        let root = digest.to_hex();
        Ok(admitted_manifests(&self.client, std::slice::from_ref(&root)).await?.contains(&root))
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
