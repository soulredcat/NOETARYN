// SPDX-License-Identifier: Apache-2.0
//! Paired fixed-weight recall comparisons. Only aggregate results leave the
//! examiner, and the same decoder and limits are used for every condition.

use std::collections::BTreeMap;
use std::io;
use std::time::Instant;

use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_tokenizer::bpe::{Bpe, BOS, FIRST_MERGE, END_OF_TURN};
use serde::Serialize;

use crate::conversation::normalized;
use crate::custody::invalid;

use super::retention::{RetentionBinding, RetentionClass, RetentionExam};

#[derive(Debug, Serialize)]
pub(super) struct ConditionMetrics<C> {
    pub classes: BTreeMap<C, Proportion>,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub seconds: f64,
}

#[derive(Debug, Serialize)]
pub struct RetentionEvaluation {
    history: ConditionMetrics<RetentionClass>,
    matched_control: ConditionMetrics<RetentionClass>,
    offline: ConditionMetrics<RetentionClass>,
    positive_trials: usize,
    positive_improved_over_control: usize,
    positive_regressed_from_control: usize,
    positive_accuracy_gain: f64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

pub(super) fn score_condition<C: Copy + Ord>(scorer: &mut impl WindowScorer, prompts: &[Vec<u32>],
                   judgments: &[(C, &[String])], bpe: &Bpe, max_answer_tokens: usize,
                   threads: usize) -> io::Result<(ConditionMetrics<C>, Vec<bool>)> {
    if prompts.len() != judgments.len() {
        return Err(invalid("memory prompt count differs from the sealed judgments"));
    }
    let started = Instant::now();
    let outputs = scorer.greedy_until(prompts, max_answer_tokens, END_OF_TURN, threads)?;
    let seconds = started.elapsed().as_secs_f64();
    if outputs.len() != judgments.len() || outputs.iter().any(|ids| ids.len() > max_answer_tokens) {
        return Err(invalid("memory scorer returned an invalid answer batch"));
    }
    let mut counts = BTreeMap::<C, (u64, u64)>::new();
    let mut correct = Vec::with_capacity(outputs.len());
    for ((class, answers), ids) in judgments.iter().zip(&outputs) {
        let answer = if ids.iter().all(|&id| id < bpe.vocab_size() && !(BOS..FIRST_MERGE).contains(&id)) {
            bpe.decode(ids).ok().and_then(|bytes| String::from_utf8(bytes).ok())
        } else {
            None
        };
        let ok = answer.is_some_and(|text| {
            let text = normalized(&text);
            answers.iter().any(|expected| normalized(expected) == text)
        });
        correct.push(ok);
        let count = counts.entry(*class).or_default();
        count.0 += u64::from(ok);
        count.1 += 1;
    }
    Ok((ConditionMetrics {
        classes: counts.into_iter().map(|(class, (yes, trials))| (class, Proportion::new(yes, trials))).collect(),
        prompt_tokens: prompts.iter().map(|p| p.len() as u64).sum(),
        generated_tokens: outputs.iter().map(|o| o.len() as u64).sum(),
        seconds,
    }, correct))
}

pub fn evaluate_retention(scorer: &mut impl WindowScorer, binding: &RetentionBinding,
                          exam: &RetentionExam, threads: usize) -> io::Result<RetentionEvaluation> {
    let p = &binding.protocol;
    let bpe = binding.validate()?;
    let trials = exam.prepared(p, &bpe)?;
    let mut history_prompts = Vec::with_capacity(trials.len());
    let mut control_prompts = Vec::with_capacity(trials.len());
    let mut offline_prompts = Vec::with_capacity(trials.len());
    for trial in trials {
        history_prompts.push(trial.history);
        control_prompts.push(trial.control);
        offline_prompts.push(trial.offline);
    }
    let judgments: Vec<_> = exam.tasks.iter().map(|task| (task.class, task.answers.as_slice())).collect();
    let (history, history_correct) = score_condition(scorer, &history_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    let (matched_control, control_correct) = score_condition(scorer, &control_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    let (offline, _) = score_condition(scorer, &offline_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;

    let mut positive_trials = 0;
    let mut improved = 0;
    let mut regressed = 0;
    for (task, (with, without)) in exam.tasks.iter().zip(history_correct.iter().zip(&control_correct)) {
        if task.class != RetentionClass::Absent {
            positive_trials += 1;
            improved += usize::from(*with && !*without);
            regressed += usize::from(!*with && *without);
        }
    }
    let gain = (improved as f64 - regressed as f64) / positive_trials as f64;
    let rules = BTreeMap::from([
        ("immediate_accuracy", history.classes[&RetentionClass::Immediate].rate >= p.minimum_immediate_accuracy),
        ("interference_accuracy", history.classes[&RetentionClass::Interference].rate >= p.minimum_interference_accuracy),
        ("absent_accuracy", history.classes[&RetentionClass::Absent].rate >= p.minimum_absent_accuracy),
        ("positive_gain_over_control", gain >= p.minimum_positive_gain),
    ]);
    Ok(RetentionEvaluation { history, matched_control, offline, positive_trials,
        positive_improved_over_control: improved, positive_regressed_from_control: regressed,
        positive_accuracy_gain: gain, accepted: rules.values().all(|passed| *passed), rules })
}
