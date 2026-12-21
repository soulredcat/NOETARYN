// SPDX-License-Identifier: Apache-2.0
//! Compare frozen language answers conditioned on reviewed graph retrieval.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::Catalog;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::ObjectStore;
use serde::Serialize;

use crate::custody::invalid;

use super::context::{self, ContextMeasurements, ContextMetrics};
use super::super::reviewed_context::ContextBudget;
use super::exam::SemanticQueryClass;
use super::recall::{SemanticRecallBinding, SemanticRecallExam};
use super::scoring::{SemanticAudit, SemanticMemoryEvaluation};
use super::super::retention_score::{score_condition, ConditionMetrics};

#[derive(Debug, Serialize)]
struct SemanticCondition {
    answers: ConditionMetrics<SemanticQueryClass>,
    context: ContextMetrics,
}

#[derive(Debug, Serialize)]
pub struct SemanticRecallEvaluation {
    pub retrieval: SemanticMemoryEvaluation,
    adjacency: SemanticCondition,
    association: SemanticCondition,
    offline: ConditionMetrics<SemanticQueryClass>,
    offline_preparation_seconds: f64,
    total_context_bytes: u64,
    reserved_positions: u64,
    multihop_trials: usize,
    multihop_improved_over_adjacency: usize,
    multihop_regressed_from_adjacency: usize,
    multihop_accuracy_gain: f64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

pub async fn evaluate_semantic_recall(scorer: &mut impl WindowScorer, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>,
                                      binding: &SemanticRecallBinding, exam: &SemanticRecallExam,
                                      threads: usize) -> io::Result<SemanticRecallEvaluation> {
    let bpe = binding.validate()?;
    exam.validate_judgments(binding)?;
    let p = &binding.candidate;
    let mut audit = SemanticAudit::prepare(catalog, &binding.graph, &exam.retrieval, true).await?;
    let mut budget = ContextBudget { candidate: p, bpe: &bpe, max_context_bytes: binding.max_context_bytes,
        max_total_context_bytes: binding.max_total_context_bytes, total_context_bytes: 0 };
    let mut adjacency_context = ContextMeasurements::default();
    let mut association_context = ContextMeasurements::default();
    let mut adjacency_prompts = Vec::with_capacity(exam.tasks.len());
    let mut association_prompts = Vec::with_capacity(exam.tasks.len());
    let mut offline_prompts = Vec::with_capacity(exam.tasks.len());
    let mut reserved_positions = 0u64;
    let mut offline_preparation_seconds = 0.0;
    for (query, task) in exam.retrieval.queries.iter().zip(&exam.tasks) {
        let started = Instant::now();
        let offline = budget.offline(&task.question)?;
        offline_preparation_seconds += started.elapsed().as_secs_f64();
        let (related, associated) = audit.retrieve_next(catalog, Arc::clone(&cas)).await?;
        let adjacency = context::build(&mut budget, catalog, &audit, related.claims.iter(), &task.question, &offline).await?;
        let association = context::build(&mut budget, catalog, &audit, associated.associations.iter().map(|entry| &entry.claim),
            &task.question, &offline).await?;
        reserved_positions += (adjacency.prompt.len() + association.prompt.len() + offline.len() + 3 * p.max_answer_tokens) as u64;
        if reserved_positions > p.max_total_positions {
            return Err(invalid("semantic recall exceeds its registered position budget"));
        }
        adjacency_context.add(query, &adjacency);
        association_context.add(query, &association);
        adjacency_prompts.push(adjacency.prompt);
        association_prompts.push(association.prompt);
        offline_prompts.push(offline);
    }
    // Only the prepared text and role framing reach the frozen decoder.
    // Relevance judgments, answer keys and access authority remain separate.
    exam.retrieval.check_catalog(catalog).await?;
    let judgments: Vec<_> = exam.retrieval.queries.iter().zip(&exam.tasks)
        .map(|(query, task)| (query.class, task.answers.as_slice())).collect();
    let (adjacency, adjacent_correct) = score_condition(scorer, &adjacency_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    exam.retrieval.check_catalog(catalog).await?;
    let (association, associated_correct) = score_condition(scorer, &association_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    exam.retrieval.check_catalog(catalog).await?;
    let (offline, _) = score_condition(scorer, &offline_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    let retrieval = audit.finish(catalog).await?;

    let mut multihop_trials = 0;
    let mut improved = 0;
    let mut regressed = 0;
    for (query, (with, without)) in exam.retrieval.queries.iter().zip(associated_correct.iter().zip(&adjacent_correct)) {
        if query.class == SemanticQueryClass::Multihop {
            multihop_trials += 1;
            improved += usize::from(*with && !*without);
            regressed += usize::from(!*with && *without);
        }
    }
    let gain = (improved as f64 - regressed as f64) / multihop_trials as f64;
    let rules = BTreeMap::from([
        ("direct_accuracy", association.classes[&SemanticQueryClass::Direct].rate >= binding.minimum_direct_accuracy),
        ("multihop_accuracy", association.classes[&SemanticQueryClass::Multihop].rate >= binding.minimum_multihop_accuracy),
        ("absent_accuracy", association.classes[&SemanticQueryClass::Absent].rate >= binding.minimum_absent_accuracy),
        ("multihop_gain_over_adjacency", gain >= binding.minimum_multihop_gain),
    ]);
    Ok(SemanticRecallEvaluation {
        accepted: retrieval.accepted && rules.values().all(|passed| *passed),
        retrieval, adjacency: SemanticCondition { answers: adjacency, context: adjacency_context.finish() },
        association: SemanticCondition { answers: association, context: association_context.finish() },
        offline, offline_preparation_seconds, total_context_bytes: budget.total_context_bytes, reserved_positions,
        multihop_trials, multihop_improved_over_adjacency: improved, multihop_regressed_from_adjacency: regressed,
        multihop_accuracy_gain: gain, rules,
    })
}
