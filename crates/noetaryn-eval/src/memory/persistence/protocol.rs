// SPDX-License-Identifier: Apache-2.0
//! Sealed prior memory and matched neutral/interfering additions.

use std::collections::BTreeSet;
use std::io;

use noetaryn_store::identity::canonical::MAX_SAFE_INTEGER;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::invalid;

use super::super::catalog::{CatalogMemoryBinding, CatalogMemoryExam, CatalogMemoryRecord};
use super::super::exam::{contains_phrase, QueryClass, RetrievalQuery};
use super::super::frozen::FrozenContextSpec;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistentRetentionBinding {
    pub format: String,
    pub format_version: u32,
    /// Each snapshot uses the same scan/output ceilings and ranking rules.
    pub catalog: CatalogMemoryBinding,
    pub candidate: FrozenContextSpec,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
    /// Additional total ceilings spanning all three snapshots and four
    /// decoding conditions (one shared question-only control).
    pub max_total_scanned_bytes: u64,
    pub max_evidence_bytes: u64,
    pub max_history_bytes: u64,
    pub max_total_replay_bytes: u64,
    /// Minimum separation between latest old observation and earliest addition.
    pub minimum_observation_gap_ms: u64,
    pub minimum_added_records: usize,
    pub minimum_baseline_accuracy: f64,
    pub minimum_baseline_gain_over_offline: f64,
    pub minimum_neutral_accuracy: f64,
    pub minimum_interference_accuracy: f64,
    pub minimum_absent_accuracy: f64,
    pub minimum_neutral_retention: f64,
    pub minimum_interference_retention: f64,
    pub maximum_interference_drop: f64,
    pub minimum_distractor_hit_gain: f64,
}

impl PersistentRetentionBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        self.catalog.validate()?;
        let rates = [self.minimum_baseline_accuracy, self.minimum_baseline_gain_over_offline, self.minimum_neutral_accuracy, self.minimum_interference_accuracy,
            self.minimum_absent_accuracy, self.minimum_neutral_retention, self.minimum_interference_retention,
            self.maximum_interference_drop, self.minimum_distractor_hit_gain];
        if self.format != "noetaryn.persistent-retention-binding" || self.format_version != 1
            || !(1..=1 << 34).contains(&self.max_total_scanned_bytes) || !(1..=1 << 34).contains(&self.max_evidence_bytes)
            || !(1..=1 << 34).contains(&self.max_total_replay_bytes) || !(1..=self.max_total_replay_bytes).contains(&self.max_history_bytes)
            || !(1..=MAX_SAFE_INTEGER).contains(&self.minimum_observation_gap_ms)
            || !(1..=999).contains(&self.minimum_added_records) || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid persistent retention format, resource budget or rule"));
        }
        self.candidate.load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistentRetentionExam {
    pub format: String,
    pub format_version: u32,
    /// Complete active inventories in the native observation order.
    pub baseline: Vec<CatalogMemoryRecord>,
    pub neutral: Vec<CatalogMemoryRecord>,
    pub interference: Vec<CatalogMemoryRecord>,
    /// Questions, relevance judgments and accepted answers are identical
    /// across the three snapshots; only the added irrelevant histories vary.
    pub queries: Vec<RetrievalQuery>,
    pub answers: Vec<Vec<String>>,
}

impl PersistentRetentionExam {
    pub fn validate(&self, binding: &PersistentRetentionBinding) -> io::Result<()> {
        binding.validate()?;
        self.prepare_exams(binding).map(|_| ())
    }

    pub(super) fn prepare_exams(&self, binding: &PersistentRetentionBinding) -> io::Result<[CatalogMemoryExam; 3]> {
        let old = self.baseline.len();
        if self.format != "noetaryn.persistent-retention-exam" || self.format_version != 1
            || self.answers.len() != self.queries.len() || !self.neutral.starts_with(&self.baseline)
            || !self.interference.starts_with(&self.baseline) || self.neutral.len() != self.interference.len()
            || self.neutral.len().saturating_sub(old) < binding.minimum_added_records {
            return Err(invalid("invalid persistent retention inventories or paired query set"));
        }
        let stages = [&self.baseline, &self.neutral, &self.interference].map(|records| CatalogMemoryExam {
            format: "noetaryn.catalog-memory-exam".into(), format_version: 1, records: records.clone(), queries: self.queries.clone(),
        });
        for stage in &stages { stage.validate(&binding.catalog)?; }
        let prefixes = stages.each_ref().map(|stage| stage.prefix(&binding.catalog));
        if prefixes[0].len() != old || prefixes[1].len() < old + binding.minimum_added_records
            || prefixes[1].len() != prefixes[2].len() {
            return Err(invalid("matched growth is outside the registered native scan prefix"));
        }
        let neutral_ids: BTreeSet<_> = self.neutral[old..].iter().map(|record| record.manifest).collect();
        let neutral_records: BTreeSet<_> = self.neutral[old..].iter().map(|record| record.record).collect();
        if self.neutral[old..].iter().zip(&self.interference[old..]).any(|(neutral, interfering)|
            neutral.bytes != interfering.bytes || neutral_ids.contains(&interfering.manifest) || neutral_records.contains(&interfering.record)) {
            return Err(invalid("neutral and interfering additions need distinct, size-matched records"));
        }
        let scanned_bytes = prefixes.iter().flat_map(|prefix| prefix.iter()).map(|entry| entry.bytes).sum::<u64>()
            * self.queries.len() as u64;
        let evidence_bytes = self.baseline.iter().chain(&self.neutral[old..]).chain(&self.interference[old..]).map(|entry| entry.bytes).sum::<u64>();
        if scanned_bytes > binding.max_total_scanned_bytes || evidence_bytes > binding.max_evidence_bytes {
            return Err(invalid("persistent retention exceeds its registered scan or evidence audit bytes"));
        }
        for (query, answers) in self.queries.iter().zip(&self.answers) {
            if !(1..=32).contains(&answers.len()) || answers.iter().any(|answer| answer.len() > 1024) {
                return Err(invalid("invalid persistent retention answer bound"));
            }
            let distinct: BTreeSet<_> = answers.iter().map(|answer| normalized(answer)).collect();
            if distinct.len() != answers.len() || distinct.contains("") || (query.class != QueryClass::Absent &&
                distinct.iter().any(|answer| contains_phrase(&query.query, answer))) {
                return Err(invalid("invalid or disclosed persistent retention answer"));
            }
        }
        Ok(stages)
    }
}
