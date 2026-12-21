// SPDX-License-Identifier: Apache-2.0
//! Examiner-authored procedural transfer and control tasks over a sealed registry.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use noetaryn_catalog::{Catalog, ProcedureInfo};
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::{check_name, invalid};

use super::super::frozen::FrozenContextSpec;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureTransferBinding {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub evaluator_sha256: Digest,
    pub candidate: FrozenContextSpec,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
    pub scan_limit: u32,
    pub max_total_scanned: u64,
    pub max_verified_bytes: u64,
    pub max_context_bytes: u64,
    pub max_total_context_bytes: u64,
    pub minimum_queries_per_class: usize,
    pub minimum_application_recall: f64,
    pub minimum_transfer_recall: f64,
    pub maximum_absent_hit_rate: f64,
    pub minimum_application_context_hit: f64,
    pub minimum_transfer_context_hit: f64,
    pub minimum_application_accuracy: f64,
    pub minimum_transfer_accuracy: f64,
    pub minimum_absent_accuracy: f64,
    pub minimum_transfer_gain_over_control: f64,
    pub minimum_transfer_gain_over_offline: f64,
}

impl ProcedureTransferBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        check_name("procedure transfer protocol", &self.name, 64)?;
        let rates = [self.minimum_application_recall, self.minimum_transfer_recall, self.maximum_absent_hit_rate,
            self.minimum_application_context_hit, self.minimum_transfer_context_hit,
            self.minimum_application_accuracy, self.minimum_transfer_accuracy, self.minimum_absent_accuracy,
            self.minimum_transfer_gain_over_control, self.minimum_transfer_gain_over_offline];
        if self.format != "noetaryn.procedure-transfer-binding" || self.format_version != 1
            || !(1..=1_000).contains(&self.scan_limit) || !(1..=2_000_000).contains(&self.max_total_scanned)
            || !(1..=1 << 34).contains(&self.max_verified_bytes)
            || !(1..=1 << 34).contains(&self.max_total_context_bytes)
            || !(1..=self.max_total_context_bytes).contains(&self.max_context_bytes)
            || !(1..=333).contains(&self.minimum_queries_per_class)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid procedure transfer format, budget or rule"));
        }
        self.candidate.load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcedureTransferClass {
    Application,
    Transfer,
    Absent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureTransferTask {
    pub class: ProcedureTransferClass,
    /// The independent examiner assigns the candidate task and the unrelated
    /// control root. Every returned procedure is chosen by native lookup.
    pub task: Digest,
    pub control_task: Digest,
    pub relevant: BTreeSet<Digest>,
    pub question: String,
    pub answers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureTransferExam {
    pub format: String,
    pub format_version: u32,
    pub procedures: Vec<ProcedureInfo>,
    pub tasks: Vec<ProcedureTransferTask>,
}

/// Whole phrases are checked without mistaking a short numeric answer for
/// a substring of a different operand. This is a literal exposure check.
pub(super) fn contains_phrase(text: &str, phrase: &str) -> bool {
    let text = normalized(text);
    let phrase = normalized(phrase);
    text.match_indices(&phrase).any(|(start, _)| {
        let end = start + phrase.len();
        let begins_inside_word = phrase.starts_with(char::is_alphanumeric)
            && text[..start].chars().next_back().is_some_and(char::is_alphanumeric);
        let ends_inside_word = phrase.ends_with(char::is_alphanumeric)
            && text[end..].chars().next().is_some_and(char::is_alphanumeric);
        !begins_inside_word && !ends_inside_word
    })
}

impl ProcedureTransferExam {
    pub fn validate(&self, binding: &ProcedureTransferBinding) -> io::Result<()> {
        binding.validate()?;
        self.validate_judgments(binding)
    }

    pub(super) fn validate_judgments(&self, binding: &ProcedureTransferBinding) -> io::Result<()> {
        if self.format != "noetaryn.procedure-transfer-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.procedures.len()) || !(1..=1_000).contains(&self.tasks.len())
            || self.procedures.windows(2).any(|w| w[0].manifest >= w[1].manifest)
            || 2 * binding.scan_limit as u64 * self.tasks.len() as u64 > binding.max_total_scanned {
            return Err(invalid("invalid procedure exam format, inventory order, count or total scan budget"));
        }
        let mut active = BTreeMap::new();
        let mut roots = BTreeSet::new();
        for entry in &self.procedures {
            if entry.active != (entry.retained && entry.sources_active && entry.superseded_by.is_none())
                || entry.readable != (entry.retained && entry.sources_active) || (entry.revoked && entry.retained)
                || entry.sources.is_empty() || !(1..=64).contains(&entry.step_count) {
                return Err(invalid("inconsistent sealed procedure access metadata"));
            }
            if entry.active {
                active.insert(entry.manifest, entry.task);
                roots.insert(entry.task);
            }
        }
        let mut questions = BTreeSet::new();
        let mut classes = BTreeMap::new();
        for task in &self.tasks {
            let absent = task.class == ProcedureTransferClass::Absent;
            let question = normalized(&task.question);
            if task.task == task.control_task || !roots.contains(&task.control_task) || task.relevant.is_empty() != absent
                || task.relevant.iter().any(|manifest| active.get(manifest) != Some(&task.task))
                || task.question.len() > 16 << 10 || question.is_empty() || !questions.insert(question)
                || !(1..=32).contains(&task.answers.len()) || task.answers.iter().any(|answer| answer.len() > 1024) {
                return Err(invalid("invalid procedure task, control, relevance or question bounds"));
            }
            let answers: BTreeSet<_> = task.answers.iter().map(|answer| normalized(answer)).collect();
            if answers.len() != task.answers.len() || answers.contains("")
                || (!absent && answers.iter().any(|answer| contains_phrase(&task.question, answer))) {
                return Err(invalid("invalid or disclosed procedure transfer answer"));
            }
            *classes.entry(task.class).or_insert(0) += 1;
        }
        for class in [ProcedureTransferClass::Application, ProcedureTransferClass::Transfer, ProcedureTransferClass::Absent] {
            if classes.get(&class).copied().unwrap_or_default() < binding.minimum_queries_per_class {
                return Err(invalid("insufficient independently authored procedural trials"));
            }
        }
        Ok(())
    }

    pub(super) async fn check_catalog(&self, catalog: &mut Catalog) -> io::Result<()> {
        let inventory = catalog.procedure_inventory(None, self.procedures.len() as u32 + 1).await
            .map_err(|_| invalid("private procedure inventory failed"))?;
        if inventory != self.procedures {
            return Err(invalid("private procedure inventory differs from the sealed registry"));
        }
        Ok(())
    }
}
