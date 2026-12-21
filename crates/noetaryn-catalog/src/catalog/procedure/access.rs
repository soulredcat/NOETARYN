// SPDX-License-Identifier: Apache-2.0
//! Bounded task retrieval and verified historical procedural reads.

use std::sync::Arc;

use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::procedure::{ProcedureRecord, MAX_PROCEDURE_BYTES, PROCEDURAL_COMPONENT};
use noetaryn_store::{Digest, ObjectStore};
use tokio_postgres::{GenericClient, IsolationLevel, Row};

use crate::catalog::{Catalog, parse_digest};
use crate::catalog::reviewed::{active_sources, source_refs, to_millis};
use crate::error::CatalogError;

use super::types::{ProcedureInfo, ProcedureLookup, ProcedureScanEntry, procedure_error};

const SELECT_INFO: &str = "SELECT p.manifest_sha256,p.record_sha256,p.task_sha256,p.scope_sha256,p.step_count,
    p.observed_at,p.retain_until,p.supersedes,p.superseded_by,p.review_status,p.reviewer,
    p.revoked_at IS NOT NULL,p.retained,p.source_count,
    ARRAY(SELECT s.source_manifest_sha256 FROM noetaryn.procedure_source s WHERE s.procedure_sha256=p.manifest_sha256
        ORDER BY s.source_manifest_sha256 COLLATE \"C\",s.source_object_sha256 COLLATE \"C\"),
    ARRAY(SELECT s.source_object_sha256 FROM noetaryn.procedure_source s WHERE s.procedure_sha256=p.manifest_sha256
        ORDER BY s.source_manifest_sha256 COLLATE \"C\",s.source_object_sha256 COLLATE \"C\")
    FROM noetaryn.procedure_access p";

fn info(row: Row) -> Result<ProcedureInfo, CatalogError> {
    let digest = |i: usize| parse_digest(row.get(i));
    let optional_digest = |i: usize| row.get::<_, Option<&str>>(i).map(parse_digest).transpose();
    let sources = source_refs(row.get(14), row.get(15), row.get::<_, i32>(13) as usize)?;
    let superseded_by = optional_digest(8)?;
    let retained: bool = row.get(12);
    Ok(ProcedureInfo { manifest: digest(0)?, record: digest(1)?, task: digest(2)?, scope: digest(3)?,
        step_count: row.get::<_, i32>(4) as usize, sources, observed_unix_ms: to_millis(row.get(5))?,
        retain_until_unix_ms: to_millis(row.get(6))?, supersedes: optional_digest(7)?, superseded_by,
        review_status: row.get::<_, &str>(9).parse()?, reviewer: row.get(10), revoked: row.get(11), retained,
        sources_active: false, readable: retained, active: retained && superseded_by.is_none() })
}

async fn infos(client: &impl GenericClient, rows: Vec<Row>) -> Result<Vec<ProcedureInfo>, CatalogError> {
    let mut entries = rows.into_iter().map(info).collect::<Result<Vec<_>, _>>()?;
    let sources: Vec<_> = entries.iter().flat_map(|e| e.sources.iter().copied()).collect();
    let active = active_sources(client, &sources).await?;
    for entry in &mut entries {
        entry.sources_active = entry.sources.iter().all(|s| active.contains_key(s));
        entry.readable &= entry.sources_active;
        entry.active &= entry.sources_active;
    }
    Ok(entries)
}

impl Catalog {
    pub async fn procedure_info(&mut self, manifest: &Digest) -> Result<ProcedureInfo, CatalogError> {
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let rows = tx.query(&format!("{SELECT_INFO} WHERE p.manifest_sha256=$1"), &[&manifest.to_hex()]).await?;
        let entry = infos(&tx, rows).await?.pop().ok_or_else(|| procedure_error("unknown reviewed procedure"))?;
        tx.commit().await?;
        Ok(entry)
    }

    /// Paged audit metadata includes historical and inaccessible versions.
    pub async fn procedure_inventory(&mut self, after: Option<Digest>, limit: u32) -> Result<Vec<ProcedureInfo>, CatalogError> {
        if !(1..=10_000).contains(&limit) {
            return Err(procedure_error("procedure inventory limit must be in 1..=10000"));
        }
        let after = after.map(|digest| digest.to_hex());
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let rows = tx.query(&format!("{SELECT_INFO} WHERE ($1::text IS NULL OR p.manifest_sha256 COLLATE \"C\" > $1::text COLLATE \"C\")
            ORDER BY p.manifest_sha256 COLLATE \"C\" LIMIT $2"), &[&after,&i64::from(limit)]).await?;
        let entries = infos(&tx, rows).await?;
        tx.commit().await?;
        Ok(entries)
    }

    /// Retrieve a bounded, digest-ordered set for the exact task concept.
    /// Applicability and instructional validity are assessed by the reader.
    pub async fn lookup_procedures(&mut self, message: CognitiveMessage<'_>, scan_limit: u32) -> Result<ProcedureLookup, CatalogError> {
        let Representation::Concept { identity: task } = message.route(PROCEDURAL_COMPONENT)? else {
            return Err(procedure_error("procedural retrieval requires a task concept identity"));
        };
        if !(1..=1_000).contains(&scan_limit) {
            return Err(procedure_error("procedure scan limit must be in 1..=1000"));
        }
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let mut rows = tx.query(&format!("{SELECT_INFO} WHERE p.task_sha256=$1 AND p.retained AND p.superseded_by IS NULL
            ORDER BY p.manifest_sha256 COLLATE \"C\" LIMIT $2"), &[&task.to_hex(), &(i64::from(scan_limit)+1)]).await?;
        let scan_limit_reached = rows.len() > scan_limit as usize;
        rows.truncate(scan_limit as usize);
        let scanned = rows.len();
        let entries = infos(&tx, rows).await?;
        let attempts = entries.iter().map(|entry| ProcedureScanEntry {
            manifest: entry.manifest, record: entry.record, active: entry.active,
        }).collect();
        let procedures: Vec<_> = entries.into_iter().filter(|entry| entry.active).collect();
        tx.commit().await?;
        Ok(ProcedureLookup { task, scan_limit, scan_limit_reached, scanned,
            inactive_sources: scanned - procedures.len(), attempts, procedures })
    }

    /// Verify a complete canonical record and its database identity. Explicit
    /// historical reading stays available while the record and sources are retained.
    pub async fn read_procedure(&mut self, cas: Arc<dyn ObjectStore>, manifest: &Digest) -> Result<Vec<u8>, CatalogError> {
        let entry = self.procedure_info(manifest).await?;
        if !entry.readable {
            return Err(procedure_error("procedure or a named source is expired, withdrawn or inaccessible"));
        }
        let digest = entry.record;
        let bytes = tokio::task::spawn_blocking(move || cas.read_small(&digest, MAX_PROCEDURE_BYTES)).await??;
        let record = ProcedureRecord::decode_verified(&bytes, digest)?;
        let identity = record.identities()?;
        if (identity.task, identity.scope, record.steps.len()) != (entry.task, entry.scope, entry.step_count) ||
            record.sources != entry.sources || record.supersedes != entry.supersedes || record.observed_unix_ms != entry.observed_unix_ms {
            return Err(procedure_error("record differs from its cataloged procedural identity or lineage"));
        }
        if !self.procedure_info(manifest).await?.readable {
            return Err(procedure_error("procedure or source access ended during verification"));
        }
        Ok(bytes)
    }

    pub async fn revoke_procedure(&mut self, manifest: &Digest, reviewer: &str, evidence: &str) -> Result<bool, CatalogError> {
        if reviewer.trim().is_empty() || evidence.trim().is_empty() {
            return Err(procedure_error("revocation requires a reviewer and evidence"));
        }
        Ok(self.client.execute("INSERT INTO noetaryn.procedure_revocation(manifest_sha256,reviewer,evidence)
            VALUES ($1,$2,$3) ON CONFLICT (manifest_sha256) DO NOTHING", &[&manifest.to_hex(),&reviewer,&evidence]).await? == 1)
    }
}
