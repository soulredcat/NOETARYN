// SPDX-License-Identifier: Apache-2.0
//! End-to-end retrieval-conditioned recall with frozen language parameters.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::Catalog;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::ObjectStore;
use serde::Serialize;

use crate::custody::invalid;

use super::super::catalog::{CatalogMemoryEvaluation, CatalogScan};
use super::super::exam::QueryClass;
use super::{CatalogRecallBinding, CatalogRecallExam};
use super::context::{ContextMeasurements, ContextMetrics, RecallContext};
use super::super::retention_score::{score_condition, ConditionMetrics};
use super::super::scoring::MemoryComparison;

#[derive(Debug, Serialize)]
struct RecallCondition {
    answers: ConditionMetrics<QueryClass>,
    context: ContextMetrics,
}

#[derive(Debug, Serialize)]
pub struct CatalogRecallEvaluation {
    pub ranking: CatalogMemoryEvaluation,
    retrieved: RecallCondition,
    observation_order: RecallCondition,
    offline: ConditionMetrics<QueryClass>,
    offline_preparation_seconds: f64,
    total_replay_bytes: u64,
    reserved_positions: u64,
    positive_trials: usize,
    positive_improved_over_control: usize,
    positive_regressed_from_control: usize,
    positive_accuracy_gain: f64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

pub async fn evaluate_catalog_recall(scorer: &mut impl WindowScorer, catalog: &Catalog, cas: Arc<dyn ObjectStore>,
                                      binding: &CatalogRecallBinding, exam: &CatalogRecallExam, threads: usize) -> io::Result<CatalogRecallEvaluation> {
    let started = Instant::now();
    let bpe = binding.validate()?;
    exam.validate_judgments(binding)?;
    let p = &binding.candidate;
    let retrieval = &exam.retrieval;
    let scan = CatalogScan::prepare(catalog, &binding.catalog, retrieval).await?;
    let mut comparison = MemoryComparison::new(retrieval.records.len(), scan.prefix.len(), started.elapsed().as_secs_f64());
    let mut context = RecallContext { catalog, cas: Arc::clone(&cas), scan: &scan, candidate: p, max_history_bytes: binding.max_history_bytes,
        max_total_replay_bytes: binding.max_total_replay_bytes, bpe: &bpe, total_replay_bytes: 0 };
    let mut retrieved_context = ContextMeasurements::default();
    let mut order_context = ContextMeasurements::default();
    let mut retrieved_prompts = Vec::with_capacity(retrieval.queries.len());
    let mut order_prompts = Vec::with_capacity(retrieval.queries.len());
    let mut offline_prompts = Vec::with_capacity(retrieval.queries.len());
    let mut reserved_positions = 0u64;
    let mut offline_preparation_seconds = 0.0;
    for query in &retrieval.queries {
        let start = Instant::now();
        let offline = context.offline(&query.query)?;
        offline_preparation_seconds += start.elapsed().as_secs_f64();
        let ranked = scan.rank(catalog, Arc::clone(&cas), query).await?;
        let order = scan.order();
        let retrieved = context.history(&ranked.identities, &query.query, offline.len()).await?;
        let control = context.history(&order.identities, &query.query, offline.len()).await?;
        reserved_positions += (retrieved.prompt.len() + control.prompt.len() + offline.len() + 3 * p.max_answer_tokens) as u64;
        if reserved_positions > p.max_total_positions {
            return Err(invalid("catalog recall exceeds its registered position budget"));
        }
        retrieved_context.add(query, &retrieved);
        order_context.add(query, &control);
        comparison.add(query, ranked, order);
        retrieved_prompts.push(retrieved.prompt);
        order_prompts.push(control.prompt);
        offline_prompts.push(offline);
    }
    // The model sees only role-framed prompts; relevance and answer keys
    // remain with the trusted scorer. Access is checked again around decoding.
    retrieval.check_catalog(catalog).await?;
    let judgments: Vec<_> = retrieval.queries.iter().zip(&exam.answers)
        .map(|(query, answers)| (query.class, answers.as_slice())).collect();
    let (retrieved, retrieved_correct) = score_condition(scorer, &retrieved_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    retrieval.check_catalog(catalog).await?;
    let (order, order_correct) = score_condition(scorer, &order_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    retrieval.check_catalog(catalog).await?;
    let (offline, _) = score_condition(scorer, &offline_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    retrieval.check_catalog(catalog).await?;

    let mut positive_trials = 0;
    let mut improved = 0;
    let mut regressed = 0;
    for (query, (with, without)) in retrieval.queries.iter().zip(retrieved_correct.iter().zip(&order_correct)) {
        if query.class != QueryClass::Absent {
            positive_trials += 1;
            improved += usize::from(*with && !*without);
            regressed += usize::from(!*with && *without);
        }
    }
    let gain = (improved as f64 - regressed as f64) / positive_trials as f64;
    let rules = BTreeMap::from([
        ("direct_accuracy", retrieved.classes[&QueryClass::Direct].rate >= binding.minimum_direct_accuracy),
        ("paraphrase_accuracy", retrieved.classes[&QueryClass::Paraphrase].rate >= binding.minimum_paraphrase_accuracy),
        ("absent_accuracy", retrieved.classes[&QueryClass::Absent].rate >= binding.minimum_absent_accuracy),
        ("positive_gain_over_control", gain >= binding.minimum_positive_gain),
    ]);
    let ranking = scan.finish(comparison, retrieval, &binding.catalog)?;
    Ok(CatalogRecallEvaluation {
        accepted: ranking.metrics.accepted && rules.values().all(|passed| *passed),
        ranking, retrieved: RecallCondition { answers: retrieved, context: retrieved_context.finish() },
        observation_order: RecallCondition { answers: order, context: order_context.finish() },
        offline, offline_preparation_seconds, total_replay_bytes: context.total_replay_bytes, reserved_positions,
        positive_trials, positive_improved_over_control: improved, positive_regressed_from_control: regressed,
        positive_accuracy_gain: gain, rules,
    })
}
