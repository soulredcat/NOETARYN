// SPDX-License-Identifier: Apache-2.0
//! Commit a canonical procedure, its lineage and designated review atomically.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use noetaryn_cognition::procedure::{ProcedureIdentities, ProcedureRecord, MAX_PROCEDURE_BYTES};
use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_store::{Digest, Manifest, ManifestKind, ObjectStore};
use tokio_postgres::Transaction;

use crate::catalog::{Catalog, MemoryApproval, Verification, parse_digest, memory::MemoryRegistration};
use crate::catalog::reviewed::{require_sources, review_times, store_reviewed_record};
use crate::error::CatalogError;

use super::types::{ProcedureReceipt, procedure_error};

pub(in crate::catalog) struct ProcedureRegistration {
    record: ProcedureRecord,
    identity: ProcedureIdentities,
    record_digest: Digest,
    observed: SystemTime,
    retain_until: SystemTime,
    approval: MemoryApproval,
}

impl ProcedureRegistration {
    pub(in crate::catalog) async fn check_parents(&self, tx: &Transaction<'_>) -> Result<(), CatalogError> {
        require_sources(tx, &self.record.sources).await?;
        if let Some(prior) = self.record.supersedes {
            let scope = tx.query_opt("SELECT scope_sha256 FROM noetaryn.procedure_record WHERE manifest_sha256=$1",
                &[&prior.to_hex()]).await?.map(|row| row.get::<_, String>(0));
            if scope.as_deref() != Some(&self.identity.scope.to_hex()) {
                return Err(procedure_error("revision requires an existing reviewed procedure of the same scope"));
            }
        }
        Ok(())
    }

    pub(in crate::catalog) async fn record(&self, tx: &Transaction<'_>, manifest: Digest) -> Result<(), CatalogError> {
        let sha = manifest.to_hex();
        let digest = self.record_digest.to_hex();
        let task = self.identity.task.to_hex();
        let scope = self.identity.scope.to_hex();
        let steps = self.record.steps.len() as i32;
        let count = self.record.sources.len() as i32;
        let prior = self.record.supersedes.map(|d| d.to_hex());
        let review_status = self.approval.status.as_str();
        let inserted = tx.execute(
            "INSERT INTO noetaryn.procedure_record (manifest_sha256,record_sha256,task_sha256,scope_sha256,step_count,
                observed_at,source_count,supersedes,review_status,reviewer,review_evidence,retain_until)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) ON CONFLICT (manifest_sha256) DO NOTHING",
            &[&sha,&digest,&task,&scope,&steps,&self.observed,&count,&prior,&review_status,
              &self.approval.reviewer,&self.approval.evidence,&self.retain_until]).await?;
        if inserted == 0 {
            let equal: bool = tx.query_one(
                "SELECT record_sha256=$2 AND task_sha256=$3 AND scope_sha256=$4 AND step_count=$5 AND observed_at=$6
                    AND source_count=$7 AND supersedes IS NOT DISTINCT FROM $8 AND review_status=$9 AND reviewer=$10
                    AND review_evidence=$11 AND retain_until=$12 FROM noetaryn.procedure_record WHERE manifest_sha256=$1",
                &[&sha,&digest,&task,&scope,&steps,&self.observed,&count,&prior,&review_status,
                  &self.approval.reviewer,&self.approval.evidence,&self.retain_until]).await?.get(0);
            let existing = tx.query("SELECT source_manifest_sha256,source_object_sha256 FROM noetaryn.procedure_source
                WHERE procedure_sha256=$1 ORDER BY source_manifest_sha256 COLLATE \"C\",source_object_sha256 COLLATE \"C\"", &[&sha]).await?
                .into_iter().map(|row| Ok(MemorySource { manifest: parse_digest(row.get(0))?, object: parse_digest(row.get(1))? }))
                .collect::<Result<Vec<_>, CatalogError>>()?;
            if !equal || existing != self.record.sources {
                return Err(procedure_error("procedure already has a different immutable approval or source lineage"));
            }
        } else {
            let manifests: Vec<_> = self.record.sources.iter().map(|s| s.manifest.to_hex()).collect();
            let objects: Vec<_> = self.record.sources.iter().map(|s| s.object.to_hex()).collect();
            tx.execute("INSERT INTO noetaryn.procedure_source (procedure_sha256,source_manifest_sha256,source_object_sha256)
                SELECT $1,* FROM unnest($2::text[],$3::text[])", &[&sha,&manifests,&objects]).await?;
        }
        Ok(())
    }
}

impl Catalog {
    pub async fn register_procedure(&mut self, cas: Arc<dyn ObjectStore>, path: PathBuf,
                                    approval: MemoryApproval, jobs: usize) -> Result<ProcedureReceipt, CatalogError> {
        let record = tokio::task::spawn_blocking(move || -> Result<_, CatalogError> {
            let mut bytes = Vec::new();
            File::open(path)?.take(MAX_PROCEDURE_BYTES + 1).read_to_end(&mut bytes)?;
            Ok(ProcedureRecord::parse(&bytes)?)
        }).await??;
        let identity = record.identities()?;
        let (observed, retain_until) = review_times(&approval, record.observed_unix_ms)?;
        let object = store_reviewed_record(&self.client, Arc::clone(&cas), &record.sources, record.canonical_bytes()?, jobs).await?;
        let parents = record.sources.iter().map(|s| s.manifest).chain(record.supersedes).collect();
        let registration = ProcedureRegistration { record, identity, record_digest: object.sha256, observed, retain_until, approval };
        let encoded = Manifest::new(ManifestKind::Procedure, parents, vec![object],
            BTreeMap::from([("format".into(), "noetaryn.procedure/1".into())]))?.encode()?;
        let receipt = self.publish_registered(cas, &encoded, Verification::Full, jobs, Some(MemoryRegistration::Procedure(&registration))).await?;
        Ok(ProcedureReceipt { procedure: self.procedure_info(&receipt.manifest).await?, newly_published: receipt.newly_published })
    }
}
