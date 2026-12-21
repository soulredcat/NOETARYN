// SPDX-License-Identifier: Apache-2.0
//! Fixed-weight working-memory retention protocols and private paired trials.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io;

use noetaryn_cognition::conversation::{visit_record, RecordTurn};
use noetaryn_cognition::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::{check_name, invalid};
use crate::protocol::Scoring;

use super::exam::MAX_RECORD_BYTES;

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
            || !(1..=1 << 40).contains(&p.checkpoint_bytes)
            || !(5..=65_536).contains(&p.context_tokens)
            || !(1..=256).contains(&p.max_answer_tokens) || p.max_answer_tokens >= p.context_tokens
            || !(1..=1 << 30).contains(&p.max_total_positions)
            || !(1..=333).contains(&p.minimum_queries_per_class)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid retention protocol format, budget or rule"));
        }
        let bpe = Bpe::load(self.tokenizer_spec_json.as_bytes(), &self.merges)
            .map_err(|_| invalid("invalid retention tokenizer"))?;
        if bpe.digest() != p.tokenizer {
            return Err(invalid("retention tokenizer identity mismatch"));
        }
        Ok(bpe)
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

fn append_query(mut context: WorkingContext, bpe: &Bpe, p: &RetentionProtocol, query: &str) -> io::Result<Vec<u32>> {
    let mut ids = Vec::new();
    bpe.encoder().text(query, &mut ids);
    context.begin_turn(CognitiveMessage::new(LANGUAGE_COMPONENT,
        Representation::BpeTokens { tokenizer: p.tokenizer, ids: Cow::Owned(ids) })?)?;
    if context.reply_room() < p.max_answer_tokens {
        return Err(invalid("private retention prompt exceeds its reserved context budget"));
    }
    Ok(context.pending().to_vec())
}

impl RetentionExam {
    pub(super) fn prepared(&self, p: &RetentionProtocol, bpe: &Bpe) -> io::Result<Vec<Trial>> {
        if self.format != "noetaryn.retention-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.tasks.len()) || bpe.digest() != p.tokenizer {
            return Err(invalid("invalid private retention exam"));
        }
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
            let history = append_query(history, bpe, p, &task.query)?;
            let control = append_query(control, bpe, p, &task.query)?;
            if history.len() != control.len() {
                return Err(invalid("paired histories require equal encoded prompt lengths"));
            }
            let offline = append_query(WorkingContext::new(p.tokenizer, bpe.vocab_size(), p.context_tokens)?,
                bpe, p, &task.query)?;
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
