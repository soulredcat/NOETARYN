// SPDX-License-Identifier: Apache-2.0
//! Scoring one candidate on an exam.

use std::collections::BTreeMap;

use noetaryn_learn::evaluation::scoring::{agreement, language, reasoning_canonical, AnswerInterface, LanguageMetrics, Scorer};
use noetaryn_learn::evaluation::stats::Proportion;
use serde::{Deserialize, Serialize};

use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExamMetrics {
    pub english_test: LanguageMetrics,
    pub agreement: BTreeMap<String, Proportion>,
    /// Split → family (and `all`) → exact-match proportion.
    pub reasoning: BTreeMap<String, BTreeMap<String, Proportion>>,
}

/// Scores `scorer` on every part of the exam.
pub fn score<S: Scorer>(scorer: &S, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, threads: usize) -> ExamMetrics {
    ExamMetrics {
        english_test: language(scorer, &exam.english_test, threads),
        agreement: agreement(scorer, &exam.agreement, threads),
        reasoning: exam
            .reasoning
            .iter()
            .map(|(split, items)| (split.clone(), reasoning_canonical(scorer, items, interface, max_answer_tokens, threads)))
            .collect(),
    }
}
