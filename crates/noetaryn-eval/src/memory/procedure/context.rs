// SPDX-License-Identifier: Apache-2.0
//! Build bounded reviewed procedural context and record paired-control match data.

use std::collections::BTreeMap;
use std::io;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ProcedureLookup};
use noetaryn_cognition::procedure::ProcedureRecord;
use noetaryn_learn::evaluation::stats::Proportion;
use serde::Serialize;

use crate::custody::invalid;

use super::audit::ProcedureAudit;
use super::protocol::{ProcedureTransferClass, ProcedureTransferTask};
use super::super::exam::contains_phrase;
use noetaryn_cognition::reviewed_context::{ContextBudget, ContextUse, ReviewedContext};

#[derive(Debug)]
pub(super) struct ProcedureContext {
    pub used: ContextUse,
    pub step_count: usize,
}

impl ProcedureContext {
    /// The positive comparison matches the number of procedures and steps,
    /// human review-status counts and exact framed prompt positions.
    pub fn matches(&self, control: &Self) -> bool {
        !self.used.included.is_empty() && self.used.included.len() == control.used.included.len()
            && self.step_count == control.step_count && self.used.prompt.len() == control.used.prompt.len()
            && (self.used.supported, self.used.uncertain, self.used.disputed) ==
                (control.used.supported, control.used.uncertain, control.used.disputed)
    }
}

fn check_exposure(record: &ProcedureRecord, task: &ProcedureTransferTask) -> io::Result<()> {
    // Assess instructional text rather than opaque provenance hashes. A
    // whole reproduced question or a literal positive answer phrase makes
    // the exercise a recall task. The independent examiner additionally
    // establishes that the problem instances and solutions are newly authored.
    let fields = [record.task.as_str(), record.skill.as_str(), record.applicability.as_str(), record.expected_result.as_str()]
        .into_iter().chain(record.steps.iter().map(String::as_str));
    for field in fields {
        if contains_phrase(field, &task.question) || (task.class != ProcedureTransferClass::Absent &&
            task.answers.iter().any(|answer| contains_phrase(field, answer))) {
            return Err(invalid("private procedure context contains a disclosed task or answer"));
        }
    }
    Ok(())
}

pub(super) async fn build(budget: &mut ContextBudget<'_>, catalog: &mut Catalog, audit: &ProcedureAudit<'_>,
    lookup: &ProcedureLookup, task: &ProcedureTransferTask, offline: &[u32]) -> io::Result<ProcedureContext> {
    let started = Instant::now();
    let mut context = ReviewedContext::new("Reviewed procedures (human assessments):\n", offline);
    let mut step_count = 0;
    for entry in &lookup.procedures {
        let verified = audit.cached(catalog, entry).await?;
        check_exposure(&verified.record, task)?;
        if !budget.append(&mut context, "Procedure", entry.manifest, entry.review_status, &verified.bytes, &task.question)? {
            break;
        }
        step_count += entry.step_count;
    }
    Ok(ProcedureContext { used: context.finish(started.elapsed().as_secs_f64()), step_count })
}

#[derive(Debug, Default, Serialize)]
pub(super) struct ProcedureContextMetrics {
    queries_with_context: u64,
    considered_records: u64,
    considered_bytes: u64,
    included_records: u64,
    included_bytes: u64,
    included_steps: u64,
    included_supported: u64,
    included_uncertain: u64,
    included_disputed: u64,
    byte_limit_stops: u64,
    token_limit_stops: u64,
    pub relevant_context: BTreeMap<ProcedureTransferClass, Proportion>,
    preparation_seconds: f64,
}

#[derive(Debug, Default)]
pub(super) struct ContextMeasurements {
    metrics: ProcedureContextMetrics,
    positives: BTreeMap<ProcedureTransferClass, (u64, u64)>,
}

impl ContextMeasurements {
    pub fn add(&mut self, task: &ProcedureTransferTask, context: &ProcedureContext, target: bool) {
        let used = &context.used;
        let metrics = &mut self.metrics;
        metrics.queries_with_context += u64::from(!used.included.is_empty());
        metrics.considered_records += used.considered_records;
        metrics.considered_bytes += used.considered_bytes;
        metrics.included_records += used.included.len() as u64;
        metrics.included_steps += context.step_count as u64;
        metrics.included_bytes += used.included_bytes;
        metrics.included_supported += used.supported;
        metrics.included_uncertain += used.uncertain;
        metrics.included_disputed += used.disputed;
        metrics.byte_limit_stops += u64::from(used.byte_limit_reached);
        metrics.token_limit_stops += u64::from(used.token_limit_reached);
        metrics.preparation_seconds += used.seconds;
        if target && task.class != ProcedureTransferClass::Absent {
            let count = self.positives.entry(task.class).or_default();
            count.0 += u64::from(used.included.iter().any(|manifest| task.relevant.contains(manifest)));
            count.1 += 1;
        }
    }

    pub fn finish(mut self) -> ProcedureContextMetrics {
        self.metrics.relevant_context = self.positives.into_iter().map(|(class, (yes, total))|
            (class, Proportion::new(yes, total))).collect();
        self.metrics
    }
}
