// SPDX-License-Identifier: Apache-2.0
//! Paired fixed-checkpoint retention and interference measurements.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::time::Instant;

use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_cognition::working::WorkingContext;
use serde::Serialize;

use crate::custody::invalid;

use super::evidence::{InventoryAudit, InventoryAuditMetrics, RetentionCatalogs};
use super::protocol::{PersistentRetentionBinding, PersistentRetentionExam};
use super::stage::{GrowthMetrics, PreparedStage, StageBudget};
use super::super::catalog::CatalogMemoryEvaluation;
use super::super::exam::{QueryClass, RetrievalQuery};
use super::super::recall::context::ContextMetrics;
use super::super::retention_score::{score_condition, ConditionMetrics};

#[derive(Debug, Default, Serialize)]
struct Transitions {
    trials: u64,
    prior_correct: u64,
    retained: u64,
    regressed: u64,
    gained: u64,
    accuracy_delta: f64,
    retention: Option<Proportion>,
}

impl Transitions {
    fn add(&mut self, prior: bool, later: bool) {
        self.trials += 1;
        self.prior_correct += u64::from(prior);
        self.retained += u64::from(prior && later);
        self.regressed += u64::from(prior && !later);
        self.gained += u64::from(!prior && later);
    }

    fn finish(&mut self) {
        self.accuracy_delta = (self.gained as f64 - self.regressed as f64) / self.trials as f64;
        self.retention = (self.prior_correct > 0).then(|| Proportion::new(self.retained, self.prior_correct));
    }
}

#[derive(Debug, Default, Serialize)]
struct PairedChanges {
    positives: Transitions,
    classes: BTreeMap<QueryClass, Transitions>,
}

fn changes(queries: &[RetrievalQuery], prior: &[bool], later: &[bool]) -> PairedChanges {
    let mut paired = PairedChanges::default();
    for (query, (&a, &b)) in queries.iter().zip(prior.iter().zip(later)) {
        paired.classes.entry(query.class).or_default().add(a, b);
        if query.class != QueryClass::Absent {
            paired.positives.add(a, b);
        }
    }
    paired.positives.finish();
    for class in paired.classes.values_mut() { class.finish(); }
    paired
}

#[derive(Debug, Serialize)]
struct StageEvaluation {
    ranking: CatalogMemoryEvaluation,
    context: ContextMetrics,
    growth: GrowthMetrics,
    answers: ConditionMetrics<QueryClass>,
    positive_accuracy: Proportion,
    replay_bytes: u64,
    scanned_bytes: u64,
    reserved_positions: u64,
}

impl StageEvaluation {
    fn new(prepared: PreparedStage, answers: ConditionMetrics<QueryClass>, correct: &[bool], queries: &[RetrievalQuery]) -> Self {
        let mut count = (0, 0);
        for (query, &right) in queries.iter().zip(correct) {
            if query.class != QueryClass::Absent {
                count.0 += u64::from(right);
                count.1 += 1;
            }
        }
        Self { ranking: prepared.ranking, context: prepared.context, growth: prepared.growth, answers,
            positive_accuracy: Proportion::new(count.0, count.1), replay_bytes: prepared.replay_bytes,
            scanned_bytes: prepared.scanned_bytes, reserved_positions: prepared.reserved_positions }
    }
}

#[derive(Debug, Serialize)]
pub struct PersistentRetentionEvaluation {
    inventory: InventoryAuditMetrics,
    baseline: StageEvaluation,
    neutral: StageEvaluation,
    interference: StageEvaluation,
    offline: ConditionMetrics<QueryClass>,
    offline_preparation_seconds: f64,
    baseline_over_offline: PairedChanges,
    neutral_from_baseline: PairedChanges,
    interference_from_baseline: PairedChanges,
    interference_from_neutral: PairedChanges,
    distractor_hit_gain: f64,
    total_scanned_bytes: u64,
    total_replay_bytes: u64,
    reserved_positions: u64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

pub async fn evaluate_persistent_retention(scorer: &mut impl WindowScorer, catalogs: &RetentionCatalogs<'_>,
    binding: &PersistentRetentionBinding, exam: &PersistentRetentionExam, threads: usize) -> io::Result<PersistentRetentionEvaluation> {
    let bpe = binding.validate()?;
    let stages = exam.prepare_exams(binding)?;
    let mut audit = InventoryAudit::prepare(catalogs, &stages, binding).await?;
    audit.verify_evidence(catalogs, exam, binding, &bpe).await?;
    let p = &binding.candidate;
    let started = Instant::now();
    let offline_prompts: Vec<_> = exam.queries.iter().map(|query|
        WorkingContext::bounded_fresh_query(&bpe, p.context_tokens, p.max_answer_tokens, &query.query)?
            .ok_or_else(|| invalid("retention question exceeds its reserved context"))).collect::<io::Result<_>>()?;
    let offline_preparation_seconds = started.elapsed().as_secs_f64();
    let positions = offline_prompts.iter().map(|prompt| (prompt.len() + p.max_answer_tokens) as u64).sum();
    if positions > p.max_total_positions { return Err(invalid("question-only retention prompts exceed the total position budget")); }
    let old: BTreeSet<_> = exam.baseline.iter().map(|entry| entry.manifest).collect();
    let mut budget = StageBudget { binding, bpe: &bpe, old: &old, offline: &offline_prompts, replay_bytes: 0, positions };
    let baseline = budget.prepare(&catalogs.baseline, &stages[0]).await?;
    let neutral = budget.prepare(&catalogs.neutral, &stages[1]).await?;
    let interference = budget.prepare(&catalogs.interference, &stages[2]).await?;
    let total_scanned_bytes = baseline.scanned_bytes + neutral.scanned_bytes + interference.scanned_bytes;
    if neutral.scanned_bytes != interference.scanned_bytes || total_scanned_bytes > binding.max_total_scanned_bytes {
        return Err(invalid("actual growth scans differ from their matched byte allowance"));
    }
    // All three snapshot prompts and the shared offline control fit the
    // registered total budgets before the candidate generates any answer.
    let judgments: Vec<_> = exam.queries.iter().zip(&exam.answers).map(|(query, answers)| (query.class, answers.as_slice())).collect();
    audit.check(catalogs, &stages).await?;
    let (baseline_answers, baseline_correct) = score_condition(scorer, &baseline.prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    audit.check(catalogs, &stages).await?;
    let (neutral_answers, neutral_correct) = score_condition(scorer, &neutral.prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    audit.check(catalogs, &stages).await?;
    let (interference_answers, interference_correct) = score_condition(scorer, &interference.prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    audit.check(catalogs, &stages).await?;
    let (offline, offline_correct) = score_condition(scorer, &offline_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    audit.check(catalogs, &stages).await?;
    let baseline = StageEvaluation::new(baseline, baseline_answers, &baseline_correct, &exam.queries);
    let neutral = StageEvaluation::new(neutral, neutral_answers, &neutral_correct, &exam.queries);
    let interference = StageEvaluation::new(interference, interference_answers, &interference_correct, &exam.queries);
    let baseline_over_offline = changes(&exam.queries, &offline_correct, &baseline_correct);
    let neutral_from_baseline = changes(&exam.queries, &baseline_correct, &neutral_correct);
    let interference_from_baseline = changes(&exam.queries, &baseline_correct, &interference_correct);
    let interference_from_neutral = changes(&exam.queries, &neutral_correct, &interference_correct);
    let distractor_hit_gain = interference.growth.positive_retrieval_hit.rate - neutral.growth.positive_retrieval_hit.rate;
    let rules = BTreeMap::from([
        ("baseline_ranking", baseline.ranking.metrics.accepted), ("neutral_ranking", neutral.ranking.metrics.accepted),
        ("interference_ranking", interference.ranking.metrics.accepted),
        ("baseline_accuracy", baseline.positive_accuracy.rate >= binding.minimum_baseline_accuracy),
        ("baseline_gain_over_offline", baseline_over_offline.positives.accuracy_delta >= binding.minimum_baseline_gain_over_offline),
        ("neutral_accuracy", neutral.positive_accuracy.rate >= binding.minimum_neutral_accuracy),
        ("interference_accuracy", interference.positive_accuracy.rate >= binding.minimum_interference_accuracy),
        ("absent_accuracy", [&baseline, &neutral, &interference].iter().all(|stage| stage.answers.classes[&QueryClass::Absent].rate >= binding.minimum_absent_accuracy)),
        ("neutral_retention", neutral_from_baseline.positives.retention.is_some_and(|rate| rate.rate >= binding.minimum_neutral_retention)),
        ("interference_retention", interference_from_baseline.positives.retention.is_some_and(|rate| rate.rate >= binding.minimum_interference_retention)),
        ("interference_drop", -interference_from_neutral.positives.accuracy_delta <= binding.maximum_interference_drop),
        ("distractor_hit_gain", distractor_hit_gain >= binding.minimum_distractor_hit_gain),
    ]);
    Ok(PersistentRetentionEvaluation { accepted: rules.values().all(|passed| *passed), inventory: audit.metrics,
        baseline, neutral, interference, offline, offline_preparation_seconds, baseline_over_offline, neutral_from_baseline,
        interference_from_baseline, interference_from_neutral, distractor_hit_gain, total_scanned_bytes,
        total_replay_bytes: budget.replay_bytes, reserved_positions: budget.positions, rules })
}
