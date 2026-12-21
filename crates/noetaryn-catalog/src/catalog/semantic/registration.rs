// SPDX-License-Identifier: Apache-2.0
//! Transactional publication of explicitly reviewed, source-bound claims.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use noetaryn_cognition::semantic::{SemanticIdentities, SemanticRecord, SemanticSource, MAX_SEMANTIC_RECORD_BYTES};
use noetaryn_store::{Digest, Manifest, ManifestKind, ObjectRef, ObjectStore};
use tokio_postgres::Transaction;

use crate::catalog::{Catalog, Verification, integrity::verify_objects, parse_digest, memory::MemoryRegistration};
use crate::error::CatalogError;

use super::sources::active_sources;
use super::types::{SemanticApproval, SemanticReceipt, from_millis, semantic_error};

pub(in crate::catalog) struct SemanticRegistration {
    record: SemanticRecord,
    identity: SemanticIdentities,
    record_digest: Digest,
    observed: SystemTime,
    retain_until: SystemTime,
    approval: SemanticApproval,
}

impl SemanticRegistration {
    pub(in crate::catalog) async fn check_parents(&self, tx: &Transaction<'_>) -> Result<(), CatalogError> {
        if active_sources(tx, &self.record.sources).await?.len() != self.record.sources.len() {
            return Err(semantic_error("a named source is absent, ineligible or no longer accessible"));
        }
        if let Some(prior) = self.record.supersedes {
            let scope = tx.query_opt("SELECT scope_sha256 FROM noetaryn.semantic_claim WHERE manifest_sha256=$1",
                &[&prior.to_hex()]).await?.map(|r| r.get::<_, String>(0));
            if scope.as_deref() != Some(&self.identity.scope.to_hex()) {
                return Err(semantic_error("revision requires an existing reviewed claim of the same scope"));
            }
        }
        Ok(())
    }

    pub(in crate::catalog) async fn record(&self, tx: &Transaction<'_>, manifest: Digest) -> Result<(), CatalogError> {
        let sha = manifest.to_hex();
        let digest = self.record_digest.to_hex();
        let subject = self.identity.subject.to_hex();
        let relation = self.identity.relation.to_hex();
        let object = self.identity.object.to_hex();
        let scope = self.identity.scope.to_hex();
        let from = self.record.valid_from_unix_ms.map(|v| v as i64);
        let until = self.record.valid_until_unix_ms.map(|v| v as i64);
        let count = self.record.sources.len() as i32;
        let prior = self.record.supersedes.map(|d| d.to_hex());
        let review_status = self.approval.status.as_str();
        let inserted = tx.execute(
            "INSERT INTO noetaryn.semantic_claim (manifest_sha256,record_sha256,subject_sha256,relation_sha256,object_sha256,
                scope_sha256,observed_at,valid_from_unix_ms,valid_until_unix_ms,source_count,supersedes,review_status,reviewer,review_evidence,retain_until)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15) ON CONFLICT (manifest_sha256) DO NOTHING",
            &[&sha,&digest,&subject,&relation,&object,&scope,&self.observed,&from,&until,&count,&prior,&review_status,
              &self.approval.reviewer,&self.approval.evidence,&self.retain_until]).await?;
        if inserted == 0 {
            let equal: bool = tx.query_one(
                "SELECT record_sha256=$2 AND subject_sha256=$3 AND relation_sha256=$4 AND object_sha256=$5 AND scope_sha256=$6
                    AND observed_at=$7 AND valid_from_unix_ms IS NOT DISTINCT FROM $8 AND valid_until_unix_ms IS NOT DISTINCT FROM $9
                    AND source_count=$10 AND supersedes IS NOT DISTINCT FROM $11 AND review_status=$12 AND reviewer=$13
                    AND review_evidence=$14 AND retain_until=$15 FROM noetaryn.semantic_claim WHERE manifest_sha256=$1",
                &[&sha,&digest,&subject,&relation,&object,&scope,&self.observed,&from,&until,&count,&prior,&review_status,
                  &self.approval.reviewer,&self.approval.evidence,&self.retain_until]).await?.get(0);
            let existing = tx.query("SELECT source_manifest_sha256,source_object_sha256 FROM noetaryn.semantic_source
                WHERE claim_sha256=$1 ORDER BY source_manifest_sha256 COLLATE \"C\",source_object_sha256 COLLATE \"C\"", &[&sha]).await?.into_iter()
                .map(|r| Ok(SemanticSource { manifest: parse_digest(r.get(0))?, object: parse_digest(r.get(1))? }))
                .collect::<Result<Vec<_>, CatalogError>>()?;
            if !equal || existing != self.record.sources {
                return Err(semantic_error("claim already has a different immutable approval or source lineage"));
            }
        } else {
            let manifests: Vec<_> = self.record.sources.iter().map(|s| s.manifest.to_hex()).collect();
            let objects: Vec<_> = self.record.sources.iter().map(|s| s.object.to_hex()).collect();
            tx.execute("INSERT INTO noetaryn.semantic_source (claim_sha256,source_manifest_sha256,source_object_sha256)
                SELECT $1,* FROM unnest($2::text[],$3::text[])", &[&sha,&manifests,&objects]).await?;
        }
        Ok(())
    }
}

impl Catalog {
    /// Publish a bounded structured record and append its designated review.
    /// Sources are verified before publication and their eligibility is checked
    /// again inside the catalog transaction.
    pub async fn register_semantic(&mut self, cas: Arc<dyn ObjectStore>, path: PathBuf, approval: SemanticApproval,
                                    jobs: usize) -> Result<SemanticReceipt, CatalogError> {
        let retain_until = from_millis(approval.retain_until_unix_ms)?;
        if approval.reviewer.trim().is_empty() || approval.evidence.trim().is_empty() || retain_until <= SystemTime::now() {
            return Err(semantic_error("admission needs a designated reviewer, review evidence and a finite future retention deadline"));
        }
        let record = tokio::task::spawn_blocking(move || -> Result<_, CatalogError> {
            let mut bytes = Vec::new();
            File::open(path)?.take(MAX_SEMANTIC_RECORD_BYTES + 1).read_to_end(&mut bytes)?;
            Ok(SemanticRecord::parse(&bytes)?)
        }).await??;
        let identity = record.identities()?;
        let observed = from_millis(record.observed_unix_ms)?;
        if observed > SystemTime::now() {
            return Err(semantic_error("observation time is in the future"));
        }
        let active = active_sources(&self.client, &record.sources).await?;
        if active.len() != record.sources.len() {
            return Err(semantic_error("a named source is absent, ineligible or no longer accessible"));
        }
        let refs: Vec<_> = active.into_iter().map(|(source, bytes)| (source.object, bytes)).collect::<BTreeMap<_, _>>().into_iter().collect();
        let bytes = record.canonical_bytes()?;
        let store = Arc::clone(&cas);
        let object = tokio::task::spawn_blocking(move || -> Result<_, CatalogError> {
            verify_objects(store.as_ref(), &refs, Verification::Full, jobs)?;
            let receipt = store.put_bytes(&bytes)?;
            if receipt.digest != Digest::of(&bytes) || receipt.bytes != bytes.len() as u64 {
                return Err(semantic_error("stored semantic record differs from its canonical bytes"));
            }
            Ok(ObjectRef { role: "record.json".into(), sha256: receipt.digest, bytes: receipt.bytes })
        }).await??;
        let parents = record.sources.iter().map(|s| s.manifest).chain(record.supersedes).collect();
        let registration = SemanticRegistration { record, identity, record_digest: object.sha256, observed, retain_until, approval };
        let encoded = Manifest::new(ManifestKind::Semantic, parents, vec![object],
            BTreeMap::from([("format".into(), "noetaryn.semantic/1".into())]))?.encode()?;
        let receipt = self.publish_registered(cas, &encoded, Verification::Full, jobs, Some(MemoryRegistration::Semantic(&registration))).await?;
        Ok(SemanticReceipt { claim: self.semantic_info(&receipt.manifest).await?, newly_published: receipt.newly_published })
    }
}
