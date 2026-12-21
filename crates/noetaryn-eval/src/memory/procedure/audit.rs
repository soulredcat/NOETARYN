// SPDX-License-Identifier: Apache-2.0
//! Audit native procedure retrieval and retain verified canonical record bytes.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ProcedureInfo, ProcedureLookup, ProcedureScanEntry};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::procedure::{ProcedureRecord, MAX_PROCEDURE_BYTES, PROCEDURAL_COMPONENT};
use noetaryn_store::{Digest, ObjectStore};
use serde::Serialize;

use crate::custody::invalid;

use super::protocol::{ProcedureTransferBinding, ProcedureTransferExam};

/// Independent linear reference over the sealed index metadata. It counts
/// retained current records with inactive sources in the scanned prefix.
fn reference(inventory: &[ProcedureInfo], task: Digest, scan_limit: u32) -> ProcedureLookup {
    let mut prefix: Vec<_> = inventory.iter().filter(|entry| entry.task == task && entry.retained && entry.superseded_by.is_none())
        .take(scan_limit as usize + 1).collect();
    let scan_limit_reached = prefix.len() > scan_limit as usize;
    prefix.truncate(scan_limit as usize);
    let scanned = prefix.len();
    let attempts = prefix.iter().map(|entry| ProcedureScanEntry {
        manifest: entry.manifest, record: entry.record, active: entry.active,
    }).collect();
    let procedures: Vec<_> = prefix.into_iter().filter(|entry| entry.active).cloned().collect();
    ProcedureLookup { task, scan_limit, scan_limit_reached, scanned, inactive_sources: scanned - procedures.len(), attempts, procedures }
}

#[derive(Debug, Serialize)]
pub(super) struct ProcedureAuditMetrics {
    inventory_sha256: Digest,
    inventory_records: usize,
    audited_lookups: usize,
    verified_records: usize,
    verified_bytes: u64,
    preparation_seconds: f64,
    reference_seconds: f64,
    verification_seconds: f64,
}

pub(super) struct VerifiedProcedure {
    pub bytes: Vec<u8>,
    pub record: ProcedureRecord,
}

pub(super) struct ProcedureAudit<'a> {
    binding: &'a ProcedureTransferBinding,
    exam: &'a ProcedureTransferExam,
    records: BTreeMap<Digest, VerifiedProcedure>,
    metrics: ProcedureAuditMetrics,
}

impl<'a> ProcedureAudit<'a> {
    pub async fn prepare(catalog: &mut Catalog, binding: &'a ProcedureTransferBinding, exam: &'a ProcedureTransferExam) -> io::Result<Self> {
        let started = Instant::now();
        exam.check_catalog(catalog).await?;
        let inventory_sha256 = Digest::of(&serde_json::to_vec(&exam.procedures).map_err(io::Error::other)?);
        Ok(Self { binding, exam, records: BTreeMap::new(), metrics: ProcedureAuditMetrics {
            inventory_sha256, inventory_records: exam.procedures.len(), preparation_seconds: started.elapsed().as_secs_f64(),
            audited_lookups: 0, verified_records: 0, verified_bytes: 0, reference_seconds: 0.0, verification_seconds: 0.0 } })
    }

    /// Retrieve the sealed root through the actual native receiver and audit
    /// all returned metadata, exact scan attempts and boundary flags.
    pub async fn retrieve(&mut self, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>, task: Digest) -> io::Result<(ProcedureLookup, f64)> {
        let started = Instant::now();
        let expected = reference(&self.exam.procedures, task, self.binding.scan_limit);
        self.metrics.reference_seconds += started.elapsed().as_secs_f64();
        let message = CognitiveMessage::new(PROCEDURAL_COMPONENT, Representation::Concept { identity: task })?;
        let started = Instant::now();
        let actual = catalog.lookup_procedures(message, self.binding.scan_limit).await
            .map_err(|_| invalid("private procedural lookup failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if actual != expected {
            return Err(invalid("native procedural lookup differs from the sealed inventory"));
        }
        for entry in &actual.procedures {
            self.verify(catalog, Arc::clone(&cas), entry).await?;
        }
        self.metrics.audited_lookups += 1;
        Ok((actual, seconds))
    }

    async fn verify(&mut self, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>, entry: &ProcedureInfo) -> io::Result<()> {
        if self.records.contains_key(&entry.manifest) {
            return Ok(());
        }
        let started = Instant::now();
        let size = cas.size(&entry.record).map_err(|_| invalid("private procedure size lookup failed"))?
            .filter(|size| (1..=MAX_PROCEDURE_BYTES).contains(size)).ok_or_else(|| invalid("private procedure record missing or oversized"))?;
        if size > self.binding.max_verified_bytes - self.metrics.verified_bytes {
            return Err(invalid("procedure transfer exceeds its registered verification-byte budget"));
        }
        let bytes = catalog.read_procedure(cas, &entry.manifest).await.map_err(|_| invalid("private procedure verification failed"))?;
        let current = catalog.procedure_info(&entry.manifest).await.map_err(|_| invalid("private procedural access recheck failed"))?;
        if bytes.len() as u64 != size || current != *entry || !current.active {
            return Err(invalid("private procedure record changed or lost access during verification"));
        }
        let record = ProcedureRecord::decode_verified(&bytes, entry.record)?;
        self.records.insert(entry.manifest, VerifiedProcedure { bytes, record });
        self.metrics.verified_records += 1;
        self.metrics.verified_bytes += size;
        self.metrics.verification_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Context uses only the exact audited bytes with still-current access.
    pub async fn cached(&self, catalog: &mut Catalog, entry: &ProcedureInfo) -> io::Result<&VerifiedProcedure> {
        let verified = self.records.get(&entry.manifest).ok_or_else(|| invalid("procedure missing from verified record cache"))?;
        let current = catalog.procedure_info(&entry.manifest).await.map_err(|_| invalid("private procedural access recheck failed"))?;
        if !current.active || current != *entry {
            return Err(invalid("private procedure access changed during context assembly"));
        }
        Ok(verified)
    }

    pub async fn finish(self, catalog: &mut Catalog) -> io::Result<ProcedureAuditMetrics> {
        if self.metrics.audited_lookups != 2 * self.exam.tasks.len() {
            return Err(invalid("procedural audit did not execute every sealed lookup"));
        }
        self.exam.check_catalog(catalog).await?;
        Ok(self.metrics)
    }
}
