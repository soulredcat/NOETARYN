// SPDX-License-Identifier: Apache-2.0
//! A bounded language-context view of verified, reviewed canonical claims.

use std::collections::BTreeMap;
use std::io;
use std::time::Instant;

use noetaryn_catalog::{Catalog, SemanticInfo};
use noetaryn_learn::evaluation::stats::Proportion;
use serde::Serialize;

use super::exam::{SemanticQuery, SemanticQueryClass};
use super::scoring::SemanticAudit;
use super::super::reviewed_context::{ContextBudget, ContextUse, ReviewedContext};

#[derive(Debug, Default, Serialize)]
pub(super) struct ContextMetrics {
    queries_with_context: u64,
    considered_claims: u64,
    considered_bytes: u64,
    included_claims: u64,
    included_bytes: u64,
    included_supported: u64,
    included_uncertain: u64,
    included_disputed: u64,
    byte_limit_stops: u64,
    token_limit_stops: u64,
    relevant_context: BTreeMap<SemanticQueryClass, Proportion>,
    preparation_seconds: f64,
}

#[derive(Debug, Default)]
pub(super) struct ContextMeasurements {
    metrics: ContextMetrics,
    positives: BTreeMap<SemanticQueryClass, (u64, u64)>,
}

impl ContextMeasurements {
    pub fn add(&mut self, query: &SemanticQuery, used: &ContextUse) {
        let metrics = &mut self.metrics;
        metrics.queries_with_context += u64::from(!used.included.is_empty());
        metrics.considered_claims += used.considered_records;
        metrics.considered_bytes += used.considered_bytes;
        metrics.included_claims += used.included.len() as u64;
        metrics.included_bytes += used.included_bytes;
        metrics.included_supported += used.supported;
        metrics.included_uncertain += used.uncertain;
        metrics.included_disputed += used.disputed;
        metrics.byte_limit_stops += u64::from(used.byte_limit_reached);
        metrics.token_limit_stops += u64::from(used.token_limit_reached);
        metrics.preparation_seconds += used.seconds;
        if query.class != SemanticQueryClass::Absent {
            let count = self.positives.entry(query.class).or_default();
            count.0 += u64::from(used.included.iter().any(|id| query.relevant_claims.contains(id)));
            count.1 += 1;
        }
    }

    pub fn finish(mut self) -> ContextMetrics {
        self.metrics.relevant_context = self.positives.into_iter().map(|(class, (yes, total))|
            (class, Proportion::new(yes, total))).collect();
        self.metrics
    }
}

/// Build complete canonical claims in the native retrieval order using the
/// shared byte, token and human-review context assembly.
pub(super) async fn build<'a>(budget: &mut ContextBudget<'_>, catalog: &mut Catalog, audit: &SemanticAudit<'_>,
    claims: impl Iterator<Item = &'a SemanticInfo>, question: &str, offline: &[u32]) -> io::Result<ContextUse> {
    let started = Instant::now();
    let mut context = ReviewedContext::new("Reviewed observations (human assessments):\n", offline);
    for claim in claims {
        let record = audit.cached_record(catalog, claim).await?;
        if !budget.append(&mut context, "Claim", claim.manifest, claim.review_status, record, question)? {
            break;
        }
    }
    context.used.seconds = started.elapsed().as_secs_f64();
    Ok(context.used)
}
