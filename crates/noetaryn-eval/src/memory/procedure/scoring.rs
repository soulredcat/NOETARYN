// SPDX-License-Identifier: Apache-2.0
//! Compare applying reviewed procedures to new problems with frozen language weights.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ProcedureLookup};
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::{Digest, ObjectStore};
use serde::Serialize;

use crate::custody::invalid;

use super::audit::{ProcedureAudit, ProcedureAuditMetrics};
use super::context::{self, ContextMeasurements, ProcedureContextMetrics};
use super::protocol::{ProcedureTransferBinding, ProcedureTransferClass, ProcedureTransferExam};
use super::super::retention_score::{score_condition, ConditionMetrics};
use super::super::reviewed_context::ContextBudget;
use super::super::scoring::ClassMetrics;

#[derive(Debug, Default, Serialize)]
struct LookupMetrics {
    classes: BTreeMap<ProcedureTransferClass, ClassMetrics>,
    scanned_records: u64,
    inactive_attempts: u64,
    scan_limit_stops: u64,
    returned_records: u64,
    seconds: f64,
}

impl LookupMetrics {
    fn add(&mut self, class: ProcedureTransferClass, relevant: &BTreeSet<Digest>, lookup: &ProcedureLookup, seconds: f64) {
        let identities: Vec<_> = lookup.procedures.iter().map(|entry| entry.manifest).collect();
        self.classes.entry(class).or_default().add(relevant, &identities);
        self.scanned_records += lookup.scanned as u64;
        self.inactive_attempts += lookup.inactive_sources as u64;
        self.scan_limit_stops += u64::from(lookup.scan_limit_reached);
        self.returned_records += identities.len() as u64;
        self.seconds += seconds;
    }

    fn finish(&mut self) {
        for class in self.classes.values_mut() {
            class.finish();
        }
    }
}

#[derive(Debug, Serialize)]
struct ProcedureCondition {
    lookup: LookupMetrics,
    context: ProcedureContextMetrics,
    answers: ConditionMetrics<ProcedureTransferClass>,
}

#[derive(Debug, Serialize)]
struct PairedGain {
    trials: usize,
    improved: usize,
    regressed: usize,
    accuracy_gain: f64,
}

fn transfer_gain(exam: &ProcedureTransferExam, target: &[bool], control: &[bool]) -> PairedGain {
    let mut trials = 0;
    let mut improved = 0;
    let mut regressed = 0;
    for (task, (&with, &without)) in exam.tasks.iter().zip(target.iter().zip(control)) {
        if task.class == ProcedureTransferClass::Transfer {
            trials += 1;
            improved += usize::from(with && !without);
            regressed += usize::from(!with && without);
        }
    }
    PairedGain { trials, improved, regressed, accuracy_gain: (improved as f64 - regressed as f64) / trials as f64 }
}

#[derive(Debug, Serialize)]
pub struct ProcedureTransferEvaluation {
    audit: ProcedureAuditMetrics,
    target: ProcedureCondition,
    control: ProcedureCondition,
    offline: ConditionMetrics<ProcedureTransferClass>,
    offline_preparation_seconds: f64,
    matched_positive_prompts: BTreeMap<ProcedureTransferClass, Proportion>,
    total_context_bytes: u64,
    reserved_positions: u64,
    transfer_gain_over_control: PairedGain,
    transfer_gain_over_offline: PairedGain,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

pub async fn evaluate_procedure_transfer(scorer: &mut impl WindowScorer, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>,
    binding: &ProcedureTransferBinding, exam: &ProcedureTransferExam, threads: usize) -> io::Result<ProcedureTransferEvaluation> {
    let bpe = binding.validate()?;
    exam.validate_judgments(binding)?;
    let p = &binding.candidate;
    let mut audit = ProcedureAudit::prepare(catalog, binding, exam).await?;
    let mut budget = ContextBudget { candidate: p, bpe: &bpe, max_context_bytes: binding.max_context_bytes,
        max_total_context_bytes: binding.max_total_context_bytes, total_context_bytes: 0 };
    let mut target_lookup = LookupMetrics::default();
    let mut control_lookup = LookupMetrics::default();
    let mut target_context = ContextMeasurements::default();
    let mut control_context = ContextMeasurements::default();
    let mut target_prompts = Vec::with_capacity(exam.tasks.len());
    let mut control_prompts = Vec::with_capacity(exam.tasks.len());
    let mut offline_prompts = Vec::with_capacity(exam.tasks.len());
    let mut matches = BTreeMap::<ProcedureTransferClass, (u64, u64)>::new();
    let mut reserved_positions = 0u64;
    let mut offline_preparation_seconds = 0.0;
    for task in &exam.tasks {
        let started = Instant::now();
        let offline = budget.offline(&task.question)?;
        offline_preparation_seconds += started.elapsed().as_secs_f64();
        let (target, seconds) = audit.retrieve(catalog, Arc::clone(&cas), task.task).await?;
        target_lookup.add(task.class, &task.relevant, &target, seconds);
        let (control, seconds) = audit.retrieve(catalog, Arc::clone(&cas), task.control_task).await?;
        control_lookup.add(task.class, &BTreeSet::new(), &control, seconds);
        let target = context::build(&mut budget, catalog, &audit, &target, task, &offline).await?;
        let control = context::build(&mut budget, catalog, &audit, &control, task, &offline).await?;
        reserved_positions += (target.used.prompt.len() + control.used.prompt.len() + offline.len() + 3 * p.max_answer_tokens) as u64;
        if reserved_positions > p.max_total_positions {
            return Err(invalid("procedure transfer exceeds its registered position budget"));
        }
        target_context.add(task, &target, true);
        control_context.add(task, &control, false);
        if task.class != ProcedureTransferClass::Absent {
            let count = matches.entry(task.class).or_default();
            count.0 += u64::from(target.matches(&control));
            count.1 += 1;
        }
        target_prompts.push(target.used.prompt);
        control_prompts.push(control.used.prompt);
        offline_prompts.push(offline);
    }
    target_lookup.finish();
    control_lookup.finish();
    // Independent relevance and answer judgments have no influence on the
    // selected context, and only role-framed input reaches the decoder.
    exam.check_catalog(catalog).await?;
    let judgments: Vec<_> = exam.tasks.iter().map(|task| (task.class, task.answers.as_slice())).collect();
    let (target, target_correct) = score_condition(scorer, &target_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    exam.check_catalog(catalog).await?;
    let (control, control_correct) = score_condition(scorer, &control_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    exam.check_catalog(catalog).await?;
    let (offline, offline_correct) = score_condition(scorer, &offline_prompts, &judgments, &bpe, p.max_answer_tokens, threads)?;
    let audit = audit.finish(catalog).await?;
    let gain_control = transfer_gain(exam, &target_correct, &control_correct);
    let gain_offline = transfer_gain(exam, &target_correct, &offline_correct);
    let matched: BTreeMap<_, _> = matches.into_iter().map(|(class, (yes, total))| (class, Proportion::new(yes, total))).collect();
    let a = ProcedureTransferClass::Application;
    let t = ProcedureTransferClass::Transfer;
    let n = ProcedureTransferClass::Absent;
    let target_context = target_context.finish();
    let rules = BTreeMap::from([
        ("application_recall", target_lookup.classes[&a].mean_recall.unwrap_or_default() >= binding.minimum_application_recall),
        ("transfer_recall", target_lookup.classes[&t].mean_recall.unwrap_or_default() >= binding.minimum_transfer_recall),
        ("absent_hit_rate", target_lookup.classes[&n].nonempty_rate.is_some_and(|rate| rate.rate <= binding.maximum_absent_hit_rate)),
        ("application_context_hit", target_context.relevant_context[&a].rate >= binding.minimum_application_context_hit),
        ("transfer_context_hit", target_context.relevant_context[&t].rate >= binding.minimum_transfer_context_hit),
        ("application_accuracy", target.classes[&a].rate >= binding.minimum_application_accuracy),
        ("transfer_accuracy", target.classes[&t].rate >= binding.minimum_transfer_accuracy),
        ("absent_accuracy", target.classes[&n].rate >= binding.minimum_absent_accuracy),
        ("transfer_gain_over_control", gain_control.accuracy_gain >= binding.minimum_transfer_gain_over_control),
        ("transfer_gain_over_offline", gain_offline.accuracy_gain >= binding.minimum_transfer_gain_over_offline),
        ("matched_positive_prompts", matched.values().all(|rate| rate.rate == 1.0)),
    ]);
    Ok(ProcedureTransferEvaluation {
        accepted: rules.values().all(|passed| *passed), audit,
        target: ProcedureCondition { lookup: target_lookup, context: target_context, answers: target },
        control: ProcedureCondition { lookup: control_lookup, context: control_context.finish(), answers: control },
        offline, offline_preparation_seconds, matched_positive_prompts: matched, total_context_bytes: budget.total_context_bytes,
        reserved_positions, transfer_gain_over_control: gain_control, transfer_gain_over_offline: gain_offline, rules,
    })
}
