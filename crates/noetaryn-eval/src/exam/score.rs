// SPDX-License-Identifier: Apache-2.0
//! Scoring one candidate on an exam.

use std::collections::BTreeMap;
use std::io;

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
    /// Condition → task (and `all`) → exact-match proportion.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub working_state: BTreeMap<String, BTreeMap<String, Proportion>>,
}

/// Scores `scorer` on every part of the exam.
pub fn score<S: Scorer>(scorer: &mut S, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, threads: usize) -> io::Result<ExamMetrics> {
    let mut reasoning = BTreeMap::new();
    for (split, items) in &exam.reasoning {
        reasoning.insert(split.clone(), reasoning_canonical(scorer, items, interface, max_answer_tokens, threads)?);
    }
    let working_state = turns::score_turns(scorer, &exam.working_state, threads)?;
    Ok(ExamMetrics { english_test: language(scorer, &exam.english_test, threads)?, agreement: agreement(scorer, &exam.agreement, threads)?, reasoning, working_state })
}
