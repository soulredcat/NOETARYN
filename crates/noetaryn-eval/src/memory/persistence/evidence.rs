// SPDX-License-Identifier: Apache-2.0
//! Seal temporal inventory identity and inspect old evidence/new distractors.

use std::collections::BTreeSet;
use std::io::{self, BufReader, Read};
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, EpisodeInfo};
use noetaryn_cognition::conversation::{visit_record, RecordTurn};
use noetaryn_store::{Digest, ObjectStore};
use noetaryn_tokenizer::bpe::Bpe;
use serde::Serialize;

use crate::conversation::normalized;
use crate::custody::invalid;

use super::protocol::{PersistentRetentionBinding, PersistentRetentionExam};
use super::super::catalog::{CatalogMemoryExam, CatalogMemoryRecord};
use super::super::exam::{contains_normalized_phrase, QueryClass, MAX_RECORD_BYTES};

#[derive(Debug)]
pub struct RetentionCatalog<'a> {
    pub catalog: &'a Catalog,
    pub cas: Arc<dyn ObjectStore>,
}

#[derive(Debug)]
pub struct RetentionCatalogs<'a> {
    pub baseline: RetentionCatalog<'a>,
    pub neutral: RetentionCatalog<'a>,
    pub interference: RetentionCatalog<'a>,
}

impl RetentionCatalogs<'_> {
    pub(super) fn stages(&self) -> [&RetentionCatalog<'_>; 3] {
        [&self.baseline, &self.neutral, &self.interference]
    }
}

#[derive(Debug, Serialize)]
pub(super) struct InventoryAuditMetrics {
    baseline_inventory_sha256: Digest,
    neutral_inventory_sha256: Digest,
    interference_inventory_sha256: Digest,
    baseline_records: usize,
    added_records_per_growth_catalog: usize,
    neutral_minimum_observation_gap_ms: u64,
    interference_minimum_observation_gap_ms: u64,
    audited_evidence_records: u64,
    audited_evidence_bytes: u64,
    audited_evidence_positions: u64,
    added_positions_per_growth_catalog: u64,
    preparation_seconds: f64,
    evidence_seconds: f64,
}

pub(super) struct InventoryAudit {
    inventory: [Vec<EpisodeInfo>; 3],
    pub metrics: InventoryAuditMetrics,
}

async fn inventory(catalog: &Catalog, expected: &CatalogMemoryExam) -> io::Result<Vec<EpisodeInfo>> {
    let entries = catalog.active_episodes(expected.records.len() as u32 + 1).await
        .map_err(|_| invalid("private retention inventory failed"))?;
    if !entries.iter().map(CatalogMemoryRecord::from).eq(expected.records.iter().cloned()) {
        return Err(invalid("private retention inventory differs from the sealed snapshot"));
    }
    Ok(entries)
}

async fn inventories(catalogs: &RetentionCatalogs<'_>, stages: &[CatalogMemoryExam; 3]) -> io::Result<[Vec<EpisodeInfo>; 3]> {
    Ok([
        inventory(catalogs.baseline.catalog, &stages[0]).await?,
        inventory(catalogs.neutral.catalog, &stages[1]).await?,
        inventory(catalogs.interference.catalog, &stages[2]).await?,
    ])
}

fn observation_gap(entries: &[EpisodeInfo], old: usize, latest_old: u64) -> io::Result<u64> {
    if entries.len() <= old { return Err(invalid("retention growth snapshot has no new records")); }
    entries[old..].iter().try_fold(u64::MAX, |minimum, entry| {
        let gap = entry.created_unix_ms.checked_sub(latest_old)
            .ok_or_else(|| invalid("added episode predates the final baseline observation"))?;
        Ok(minimum.min(gap))
    })
}

fn digest(entries: &[EpisodeInfo]) -> io::Result<Digest> {
    Ok(Digest::of(&serde_json::to_vec(entries).map_err(io::Error::other)?))
}

impl InventoryAudit {
    pub async fn prepare(catalogs: &RetentionCatalogs<'_>, stages: &[CatalogMemoryExam; 3], binding: &PersistentRetentionBinding) -> io::Result<Self> {
        let started = Instant::now();
        let inventory = inventories(catalogs, stages).await?;
        let old = inventory[0].len();
        if !inventory[1].starts_with(&inventory[0]) || !inventory[2].starts_with(&inventory[0]) {
            return Err(invalid("baseline access or approval metadata changed across growth snapshots"));
        }
        if inventory[1][old..].iter().zip(&inventory[2][old..]).any(|(neutral, interfering)|
            (neutral.created_unix_ms, neutral.last_turn_unix_ms) != (interfering.created_unix_ms, interfering.last_turn_unix_ms)) {
            return Err(invalid("growth episodes differ in their matched observation windows"));
        }
        let latest_old = inventory[0].iter().map(|entry| entry.last_turn_unix_ms).max().ok_or_else(|| invalid("empty baseline inventory"))?;
        let neutral_gap = observation_gap(&inventory[1], old, latest_old)?;
        let interference_gap = observation_gap(&inventory[2], old, latest_old)?;
        if neutral_gap < binding.minimum_observation_gap_ms || interference_gap < binding.minimum_observation_gap_ms {
            return Err(invalid("growth catalogs do not meet the registered observation gap"));
        }
        let metrics = InventoryAuditMetrics { baseline_inventory_sha256: digest(&inventory[0])?, neutral_inventory_sha256: digest(&inventory[1])?,
            interference_inventory_sha256: digest(&inventory[2])?, baseline_records: old, added_records_per_growth_catalog: inventory[1].len() - old,
            neutral_minimum_observation_gap_ms: neutral_gap, interference_minimum_observation_gap_ms: interference_gap,
            audited_evidence_records: 0, audited_evidence_bytes: 0, audited_evidence_positions: 0, added_positions_per_growth_catalog: 0, preparation_seconds: started.elapsed().as_secs_f64(), evidence_seconds: 0.0 };
        Ok(Self { inventory, metrics })
    }

    pub async fn check(&self, catalogs: &RetentionCatalogs<'_>, stages: &[CatalogMemoryExam; 3]) -> io::Result<()> {
        if inventories(catalogs, stages).await? != self.inventory {
            return Err(invalid("sealed retention access or observation metadata changed"));
        }
        Ok(())
    }

    /// Read the prior episodes once and every new distractor in both growth
    /// catalogs. A positive accepted literal answer must have been present
    /// in designated old evidence, and may not appear in irrelevant records.
    pub async fn verify_evidence(&mut self, catalogs: &RetentionCatalogs<'_>, exam: &PersistentRetentionExam,
                                 binding: &PersistentRetentionBinding, bpe: &Bpe) -> io::Result<()> {
        let started = Instant::now();
        let mut judgments: Vec<_> = exam.queries.iter().zip(&exam.answers).map(|(query, answers)| {
            let absent = query.class == QueryClass::Absent;
            Judgment { question: normalized(&query.query), answers: if absent { Vec::new() } else { answers.iter().map(|a| normalized(a)).collect() },
                relevant: &query.relevant, old_evidence: absent }
        }).collect();
        let old = self.inventory[0].len();
        let mut neutral_positions = Vec::with_capacity(self.inventory[1].len() - old);
        for (stage, catalog) in catalogs.stages().into_iter().enumerate() {
            let start = if stage == 0 { 0 } else { old };
            for (index, entry) in self.inventory[stage][start..].iter().enumerate() {
                if entry.record_bytes > binding.max_evidence_bytes - self.metrics.audited_evidence_bytes {
                    return Err(invalid("persistent retention evidence-byte budget exhausted"));
                }
                let positions = audit_record(catalog, entry, stage != 0, &mut judgments, bpe).await?;
                if stage == 1 {
                    neutral_positions.push(positions);
                } else if stage == 2 && neutral_positions[index] != positions {
                    return Err(invalid("growth episodes differ in their matched role-framed token lengths"));
                }
                self.metrics.audited_evidence_positions += positions;
                self.metrics.audited_evidence_records += 1;
                self.metrics.audited_evidence_bytes += entry.record_bytes;
            }
        }
        if judgments.iter().any(|judgment| !judgment.old_evidence) {
            return Err(invalid("a positive retention task has no literal accepted answer in its old relevant evidence"));
        }
        self.metrics.added_positions_per_growth_catalog = neutral_positions.iter().sum();
        self.metrics.evidence_seconds = started.elapsed().as_secs_f64();
        Ok(())
    }
}

struct Judgment<'a> {
    question: String,
    answers: Vec<String>,
    relevant: &'a BTreeSet<Digest>,
    old_evidence: bool,
}

async fn audit_record(catalog: &RetentionCatalog<'_>, entry: &EpisodeInfo, added: bool,
                      judgments: &mut [Judgment<'_>], bpe: &Bpe) -> io::Result<u64> {
    let reader = catalog.catalog.open_episode(Arc::clone(&catalog.cas), &entry.manifest).await
        .map_err(|_| invalid("private retention evidence access failed"))?;
    let mut encoder = bpe.encoder();
    let mut tokens = Vec::new();
    let mut positions = 1; // The verified dialogue's single beginning-of-sequence token.
    let summary = visit_record(BufReader::new(reader.take(entry.record_bytes + 1)), MAX_RECORD_BYTES, |turn| {
        let text = match turn { RecordTurn::User { text, .. } | RecordTurn::Assistant { text, .. } => text };
        tokens.clear();
        encoder.text(text, &mut tokens);
        positions += tokens.len() as u64 + 2; // Each turn has a role and closing marker.
        let text = normalized(text);
        for judgment in &mut *judgments {
            if added && contains_normalized_phrase(&text, &judgment.question) {
                return Err(invalid("new distractor contains a private retention question"));
            }
            if judgment.answers.iter().any(|answer| contains_normalized_phrase(&text, answer)) {
                if added || !judgment.relevant.contains(&entry.manifest) {
                    return Err(invalid("irrelevant or added episode discloses a private retention answer"));
                }
                judgment.old_evidence = true;
            }
        }
        Ok(())
    }).map_err(|_| invalid("private retention evidence audit failed"))?;
    if summary.record_sha256 != entry.record || summary.record_bytes != entry.record_bytes || !summary.complete_pairs
        || !summary.timestamps_complete || !summary.timestamps_monotonic || summary.created_unix_ms != Some(entry.created_unix_ms)
        || summary.last_recorded_unix_ms != Some(entry.last_turn_unix_ms)
        || catalog.catalog.episode_info(&entry.manifest).await.map_err(|_| invalid("private evidence access recheck failed"))? != *entry {
        return Err(invalid("retention evidence identity, observation or access mismatch"));
    }
    Ok(positions)
}
