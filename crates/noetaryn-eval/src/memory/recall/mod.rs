// SPDX-License-Identifier: Apache-2.0
//! Frozen retrieval-conditioned recall protocol and private answer judgments.

use std::collections::BTreeSet;
use std::io;

use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::invalid;

use super::catalog::{CatalogMemoryBinding, CatalogMemoryExam};
use super::exam::QueryClass;
use super::frozen::FrozenContextSpec;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogRecallBinding {
    pub format: String,
    pub format_version: u32,
    pub catalog: CatalogMemoryBinding,
    pub candidate: FrozenContextSpec,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
    /// Logical record bytes reserved per query, in each history condition.
    pub max_history_bytes: u64,
    /// Logical bytes reserved over both history conditions and all queries.
    pub max_total_replay_bytes: u64,
    pub minimum_direct_accuracy: f64,
    pub minimum_paraphrase_accuracy: f64,
    pub minimum_absent_accuracy: f64,
    pub minimum_positive_gain: f64,
}

impl CatalogRecallBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        self.catalog.validate()?;
        let rates = [self.minimum_direct_accuracy, self.minimum_paraphrase_accuracy,
            self.minimum_absent_accuracy, self.minimum_positive_gain];
        if self.format != "noetaryn.catalog-recall-binding" || self.format_version != 1
            || !(1..=1 << 34).contains(&self.max_total_replay_bytes)
            || !(1..=self.max_total_replay_bytes).contains(&self.max_history_bytes)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid catalog recall binding, replay budget or rule"));
        }
        self.candidate.load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogRecallExam {
    pub format: String,
    pub format_version: u32,
    pub retrieval: CatalogMemoryExam,
    /// Acceptable answer strings, one list for each retrieval query in its
    /// sealed order. The retriever and decoder never receive these keys.
    pub answers: Vec<Vec<String>>,
}

impl CatalogRecallExam {
    pub fn validate(&self, binding: &CatalogRecallBinding) -> io::Result<()> {
        binding.validate()?;
        self.validate_judgments(binding)
    }

    pub(super) fn validate_judgments(&self, binding: &CatalogRecallBinding) -> io::Result<()> {
        if self.format != "noetaryn.catalog-recall-exam" || self.format_version != 1
            || self.answers.len() != self.retrieval.queries.len() {
            return Err(invalid("invalid catalog recall exam or answer count"));
        }
        self.retrieval.validate(&binding.catalog)?;
        for (query, answers) in self.retrieval.queries.iter().zip(&self.answers) {
            if !(1..=32).contains(&answers.len()) || answers.iter().any(|answer| answer.len() > 1024) {
                return Err(invalid("invalid catalog recall answer bound"));
            }
            let distinct: BTreeSet<_> = answers.iter().map(|answer| normalized(answer)).collect();
            if distinct.len() != answers.len() || distinct.contains("")
                || (query.class != QueryClass::Absent && distinct.iter().any(|answer| normalized(&query.query).contains(answer))) {
                return Err(invalid("invalid or disclosed private recall answer"));
            }
        }
        Ok(())
    }
}

pub(super) mod context;
mod score;

pub use score::{evaluate_catalog_recall, CatalogRecallEvaluation};
