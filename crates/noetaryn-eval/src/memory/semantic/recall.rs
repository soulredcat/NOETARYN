// SPDX-License-Identifier: Apache-2.0
//! Frozen semantic-context comparison with independent answer judgments.

use std::collections::BTreeSet;
use std::io;

use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::conversation::normalized;
use crate::custody::invalid;

use super::exam::{SemanticMemoryExam, SemanticMemoryProtocol, SemanticQueryClass};
use super::super::frozen::FrozenContextSpec;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticRecallBinding {
    pub format: String,
    pub format_version: u32,
    pub graph: SemanticMemoryProtocol,
    pub candidate: FrozenContextSpec,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
    /// Logical claim bytes considered in each query's context condition.
    pub max_context_bytes: u64,
    /// Logical claim bytes considered across both conditions and all queries.
    pub max_total_context_bytes: u64,
    pub minimum_direct_accuracy: f64,
    pub minimum_multihop_accuracy: f64,
    pub minimum_absent_accuracy: f64,
    pub minimum_multihop_gain: f64,
}

impl SemanticRecallBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        self.graph.validate()?;
        let rates = [self.minimum_direct_accuracy, self.minimum_multihop_accuracy,
            self.minimum_absent_accuracy, self.minimum_multihop_gain];
        if self.format != "noetaryn.semantic-recall-binding" || self.format_version != 1
            || !(1..=1 << 34).contains(&self.max_total_context_bytes)
            || !(1..=self.max_total_context_bytes).contains(&self.max_context_bytes)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid semantic recall binding, context budget or rule"));
        }
        self.candidate.load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticRecallTask {
    pub question: String,
    pub answers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticRecallExam {
    pub format: String,
    pub format_version: u32,
    pub retrieval: SemanticMemoryExam,
    /// One independently authored question and answer set for each graph
    /// query in its sealed order. The root is independently assigned.
    pub tasks: Vec<SemanticRecallTask>,
}

impl SemanticRecallExam {
    pub fn validate(&self, binding: &SemanticRecallBinding) -> io::Result<()> {
        binding.validate()?;
        self.validate_judgments(binding)
    }

    pub(super) fn validate_judgments(&self, binding: &SemanticRecallBinding) -> io::Result<()> {
        if self.format != "noetaryn.semantic-recall-exam" || self.format_version != 1
            || self.tasks.len() != self.retrieval.queries.len() {
            return Err(invalid("invalid semantic recall exam or task count"));
        }
        self.retrieval.validate(&binding.graph)?;
        let mut questions = BTreeSet::new();
        for (query, task) in self.retrieval.queries.iter().zip(&self.tasks) {
            let question = normalized(&task.question);
            if task.question.len() > 16 << 10 || question.is_empty() || !questions.insert(question.clone())
                || !(1..=32).contains(&task.answers.len()) || task.answers.iter().any(|answer| answer.len() > 1024) {
                return Err(invalid("invalid private semantic question or answer bound"));
            }
            let distinct: BTreeSet<_> = task.answers.iter().map(|answer| normalized(answer)).collect();
            if distinct.len() != task.answers.len() || distinct.contains("")
                || (query.class != SemanticQueryClass::Absent && distinct.iter().any(|answer| question.contains(answer))) {
                return Err(invalid("invalid or disclosed private semantic recall answer"));
            }
        }
        Ok(())
    }
}
