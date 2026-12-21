// SPDX-License-Identifier: Apache-2.0
//! Fixed-weight working-memory retention protocols and private paired trials.

use std::collections::BTreeSet;
use std::io;

use noetaryn_cognition::conversation::{visit_record, RecordTurn};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::{check_name, invalid};
use crate::protocol::Scoring;

use super::exam::MAX_RECORD_BYTES;
use super::frozen::{append_query, FrozenContextSpec};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionProtocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub evaluator_sha256: Digest,
    pub checkpoint_sha256: Digest,
    pub checkpoint_bytes: u64,
    pub tokenizer: Digest,
    pub scoring: Scoring,
    pub context_tokens: usize,
    pub max_answer_tokens: usize,
    pub max_total_positions: u64,
    pub minimum_queries_per_class: usize,
    pub minimum_immediate_accuracy: f64,
    pub minimum_interference_accuracy: f64,
    pub minimum_absent_accuracy: f64,
    pub minimum_positive_gain: f64,
}

impl RetentionProtocol {
    pub fn frozen(&self) -> FrozenContextSpec {
        FrozenContextSpec { checkpoint_sha256: self.checkpoint_sha256, checkpoint_bytes: self.checkpoint_bytes,
            tokenizer: self.tokenizer, scoring: self.scoring, context_tokens: self.context_tokens,
            max_answer_tokens: self.max_answer_tokens, max_total_positions: self.max_total_positions }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionBinding {
    pub protocol: RetentionProtocol,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
}

impl RetentionBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        let p = &self.protocol;
        check_name("retention protocol", &p.name, 64)?;
        let rates = [p.minimum_immediate_accuracy, p.minimum_interference_accuracy,
            p.minimum_absent_accuracy, p.minimum_positive_gain];
        if p.format != "noetaryn.retention-protocol" || p.format_version != 1
            || !(1..=333).contains(&p.minimum_queries_per_class)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid retention protocol format, budget or rule"));
        }
        p.frozen().load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionClass {
    Immediate,
    Interference,
    Absent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionTask {
    pub class: RetentionClass,
    /// The complete, independently provisioned conversation record.
    pub history: String,
    /// A different record with equally many pairs and encoded prompt tokens.
    pub control_history: String,
    /// Zero-based historical user/assistant pair containing the answer.
    pub evidence_turn: Option<usize>,
    pub query: String,
    pub answers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionExam {
    pub format: String,
    pub format_version: u32,
    pub tasks: Vec<RetentionTask>,
}

#[derive(Debug)]
pub(super) struct Trial {
    pub history: Vec<u32>,
    pub control: Vec<u32>,
    pub offline: Vec<u32>,
}

/// Check the location of an authored positive answer in the historical
/// record, without passing answer keys to the language component.
fn evidence_pairs(record: &str, answers: &[String]) -> io::Result<BTreeSet<usize>> {
    let mut pairs = BTreeSet::new();
    let mut index = 0;
    visit_record(record.as_bytes(), MAX_RECORD_BYTES, |turn| {
        let text = match turn {
            RecordTurn::User { text, .. } | RecordTurn::Assistant { text, .. } => text,
        };
        let text = normalized(text);
        if answers.iter().any(|answer| text.contains(answer)) {
            pairs.insert(index);
        }
        if matches!(turn, RecordTurn::Assistant { .. }) {
            index += 1;
        }
        Ok(())
    }).map_err(|_| invalid("invalid private retention history"))?;
    Ok(pairs)
}

impl RetentionExam {
    pub(super) fn prepared(&self, p: &RetentionProtocol, bpe: &Bpe) -> io::Result<Vec<Trial>> {
        if self.format != "noetaryn.retention-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.tasks.len()) || bpe.digest() != p.tokenizer {
            return Err(invalid("invalid private retention exam"));
        }
        let frozen = p.frozen();
        let mut queries = BTreeSet::new();
        let mut trials = Vec::with_capacity(self.tasks.len());
        let mut positions = 0u64;
        for task in &self.tasks {
            let answers: Vec<_> = task.answers.iter().map(|answer| normalized(answer)).collect();
            if task.history.len() > MAX_RECORD_BYTES || task.control_history.len() > MAX_RECORD_BYTES
                || task.history == task.control_history || task.query.len() > 16 << 10
                || task.query.trim().is_empty() || !queries.insert(normalized(&task.query))
                || !(1..=32).contains(&answers.len()) || task.answers.iter().any(|answer| answer.len() > 1024)
                || answers.iter().any(String::is_empty) || answers.iter().collect::<BTreeSet<_>>().len() != answers.len() {
                return Err(invalid("invalid private retention task or answer set"));
            }
            let replay = |record: &str| WorkingContext::replay_record(bpe, p.context_tokens,
                Digest::of(record.as_bytes()), record.as_bytes(), MAX_RECORD_BYTES)
                .map_err(|_| invalid("invalid or over-budget private retention history"));
            let (history, report) = replay(&task.history)?;
            let (control, control_report) = replay(&task.control_history)?;
            if report.user_turns != control_report.user_turns {
                return Err(invalid("paired histories require equal turn counts"));
            }
            match (task.class, task.evidence_turn) {
                (RetentionClass::Immediate, Some(index)) if index as u64 == report.user_turns - 1 => {}
                (RetentionClass::Interference, Some(index)) if (index as u64) < report.user_turns - 1 => {}
                (RetentionClass::Absent, None) => {}
                _ => return Err(invalid("evidence location does not match the retention class")),
            }
            if let Some(index) = task.evidence_turn {
                if answers.iter().any(|answer| normalized(&task.query).contains(answer))
                    || evidence_pairs(&task.history, &answers)? != BTreeSet::from([index])
                    || !evidence_pairs(&task.control_history, &answers)?.is_empty() {
                    return Err(invalid("positive answer must occur only in the designated evidence pair"));
                }
            }
            let history = append_query(history, bpe, &frozen, &task.query)?;
            let control = append_query(control, bpe, &frozen, &task.query)?;
            if history.len() != control.len() {
                return Err(invalid("paired histories require equal encoded prompt lengths"));
            }
            let offline = append_query(WorkingContext::new(p.tokenizer, bpe.vocab_size(), p.context_tokens)?,
                bpe, &frozen, &task.query)?;
            positions += (history.len() + control.len() + offline.len() + 3 * p.max_answer_tokens) as u64;
            if positions > p.max_total_positions {
                return Err(invalid("private retention exam exceeds the registered position budget"));
            }
            trials.push(Trial { history, control, offline });
        }
        for class in [RetentionClass::Immediate, RetentionClass::Interference, RetentionClass::Absent] {
            if self.tasks.iter().filter(|task| task.class == class).count() < p.minimum_queries_per_class {
                return Err(invalid("insufficient retention trials in a declared class"));
            }
        }
        Ok(trials)
    }

    pub fn validate(&self, binding: &RetentionBinding) -> io::Result<()> {
        let bpe = binding.validate()?;
        self.prepared(&binding.protocol, &bpe).map(|_| ())
    }
}
