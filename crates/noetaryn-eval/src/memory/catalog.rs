// SPDX-License-Identifier: Apache-2.0
//! Independent ranking against a privately provisioned permanent catalog.
//! The sealed identities and actual bounded scan must agree for every query.

use std::collections::BTreeSet;
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, EpisodeInfo, EpisodeScanEntry, EpisodeSearchLimits};
use noetaryn_store::{Digest, ObjectStore};
use serde::{Deserialize, Serialize};

use crate::custody::invalid;

use super::exam::{validate_queries, MemoryProtocol, RetrievalQuery, MAX_RECORD_BYTES};
use super::scoring::{observation_order, MemoryComparison, MemoryEvaluation, RankedResults};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogMemoryBinding {
    pub format: String,
    pub format_version: u32,
    pub protocol: MemoryProtocol,
    pub max_scan_bytes: u64,
}

impl CatalogMemoryBinding {
    pub fn validate(&self) -> io::Result<()> {
        self.protocol.validate()?;
        if self.format != "noetaryn.catalog-memory-binding" || self.format_version != 1
            || !(1..=self.protocol.max_total_scanned_bytes).contains(&self.max_scan_bytes) {
            return Err(invalid("invalid catalog memory binding or per-query byte ceiling"));
        }
        Ok(())
    }
}

/// One entry in the examiner's ordered set of active episodes. Relevance
/// judgments in this exam name episode manifests, which bind the records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogMemoryRecord {
    pub manifest: Digest,
    pub record: Digest,
    pub bytes: u64,
}

impl From<&EpisodeInfo> for CatalogMemoryRecord {
    fn from(entry: &EpisodeInfo) -> Self {
        Self { manifest: entry.manifest, record: entry.record, bytes: entry.record_bytes }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogMemoryExam {
    pub format: String,
    pub format_version: u32,
    /// All active episodes in the examiner's dedicated catalog, including
    /// those outside the bounded scan prefix.
    pub records: Vec<CatalogMemoryRecord>,
    pub queries: Vec<RetrievalQuery>,
}

impl CatalogMemoryExam {
    fn prefix(&self, binding: &CatalogMemoryBinding) -> &[CatalogMemoryRecord] {
        let mut bytes = 0;
        let count = self.records.iter().take(binding.protocol.scan_limit).take_while(|entry| {
            bytes += entry.bytes;
            bytes <= binding.max_scan_bytes
        }).count();
        &self.records[..count]
    }

    pub fn validate(&self, binding: &CatalogMemoryBinding) -> io::Result<()> {
        binding.validate()?;
        if self.format != "noetaryn.catalog-memory-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.records.len()) {
            return Err(invalid("invalid catalog memory exam format or record count"));
        }
        let manifests: BTreeSet<_> = self.records.iter().map(|entry| entry.manifest).collect();
        let transcripts: BTreeSet<_> = self.records.iter().map(|entry| entry.record).collect();
        if manifests.len() != self.records.len() || transcripts.len() != self.records.len()
            || self.records.iter().any(|entry| !(1..=MAX_RECORD_BYTES as u64).contains(&entry.bytes)) {
            return Err(invalid("catalog memory exam needs distinct bounded records"));
        }
        validate_queries(&binding.protocol, &self.queries, &manifests)?;
        let bytes = self.prefix(binding).iter().map(|entry| entry.bytes).sum::<u64>();
        if bytes * self.queries.len() as u64 > binding.protocol.max_total_scanned_bytes {
            return Err(invalid("catalog memory exam exceeds its registered total scan budget"));
        }
        Ok(())
    }

    /// Check the full active set, so a missing, extra or withdrawn episode
    /// invalidates the comparison rather than silently changing its data.
    async fn check_catalog(&self, catalog: &Catalog) -> io::Result<()> {
        let available = catalog.active_episodes(self.records.len() as u32 + 1).await
            .map_err(|_| invalid("private catalog episode inventory failed"))?;
        if !available.iter().map(CatalogMemoryRecord::from).eq(self.records.iter().cloned()) {
            return Err(invalid("active private catalog differs from the sealed record set"));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct CatalogMemoryEvaluation {
    pub catalog_records_sha256: Digest,
    pub scan_records_sha256: Digest,
    pub metrics: MemoryEvaluation,
}

pub async fn evaluate_catalog_memory(catalog: &Catalog, cas: Arc<dyn ObjectStore>,
                                     binding: &CatalogMemoryBinding, exam: &CatalogMemoryExam) -> io::Result<CatalogMemoryEvaluation> {
    let started = Instant::now();
    exam.validate(binding)?;
    exam.check_catalog(catalog).await?;
    let p = &binding.protocol;
    let prefix = exam.prefix(binding);
    let bytes = prefix.iter().map(|entry| entry.bytes).sum::<u64>();
    let expected: Vec<_> = prefix.iter().map(|entry| EpisodeScanEntry {
        manifest: entry.manifest, record: entry.record, bytes: entry.bytes, scanned: true,
    }).collect();
    let eligible: BTreeSet<_> = prefix.iter().map(|entry| entry.manifest).collect();
    let limits = EpisodeSearchLimits { scan_limit: p.scan_limit as u32, top: p.top as u32,
        max_line_bytes: MAX_RECORD_BYTES, max_scan_bytes: Some(binding.max_scan_bytes) };
    let mut comparison = MemoryComparison::new(exam.records.len(), prefix.len(), started.elapsed().as_secs_f64());
    for query in &exam.queries {
        let started = Instant::now();
        let result = catalog.search_episodes_bounded(Arc::clone(&cas), &query.query, limits).await
            .map_err(|_| invalid("private catalog retrieval failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if result.attempts != expected || result.scanned != prefix.len() || result.reserved_bytes != bytes
            || result.scanned_bytes != bytes || result.access_ended != 0 || result.hits.len() > p.top {
            return Err(invalid("actual catalog scan differs from the sealed prefix or access ended"));
        }
        let identities: Vec<_> = result.hits.into_iter().map(|hit| hit.episode).collect();
        let distinct: BTreeSet<_> = identities.iter().copied().collect();
        if distinct.len() != identities.len() || !distinct.is_subset(&eligible) {
            return Err(invalid("catalog returned identities outside its sealed scan prefix"));
        }
        let lexical = RankedResults { identities, records_scanned: result.scanned as u64, bytes_scanned: bytes, seconds };
        let order = observation_order(prefix.iter().map(|entry| entry.manifest), p.top);
        comparison.add(query, lexical, order);
    }
    exam.check_catalog(catalog).await?;
    Ok(CatalogMemoryEvaluation {
        catalog_records_sha256: Digest::of(&serde_json::to_vec(&exam.records).map_err(io::Error::other)?),
        scan_records_sha256: Digest::of(&serde_json::to_vec(prefix).map_err(io::Error::other)?),
        metrics: comparison.finish(p),
    })
}
