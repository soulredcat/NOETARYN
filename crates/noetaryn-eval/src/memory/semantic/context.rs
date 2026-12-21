// SPDX-License-Identifier: Apache-2.0
//! A bounded language-context view of verified, reviewed canonical claims.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::io;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ReviewStatus, SemanticInfo};
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::Serialize;

use crate::custody::invalid;

use super::exam::{SemanticQuery, SemanticQueryClass};
use super::recall::SemanticRecallBinding;
use super::scoring::SemanticAudit;
use super::super::frozen::bounded_fresh_query;

#[derive(Debug, Default)]
pub(super) struct ContextUse {
    pub prompt: Vec<u32>,
    included: Vec<Digest>,
    considered_claims: u64,
    considered_bytes: u64,
    included_bytes: u64,
    supported: u64,
    uncertain: u64,
    disputed: u64,
    byte_limit_reached: bool,
    token_limit_reached: bool,
    seconds: f64,
}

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
        metrics.considered_claims += used.considered_claims;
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

pub(super) struct SemanticContext<'a> {
    pub binding: &'a SemanticRecallBinding,
    pub bpe: &'a Bpe,
    pub total_context_bytes: u64,
}

impl SemanticContext<'_> {
    pub fn offline(&self, question: &str) -> io::Result<Vec<u32>> {
        bounded_fresh_query(self.bpe, &self.binding.candidate, question)?
            .ok_or_else(|| invalid("semantic question exceeds its reserved context budget"))
    }

    /// Append whole reviewed records in retrieval order, retaining their exact
    /// canonical text and attaching review metadata. No record is rewritten
    /// or partly admitted into the prompt.
    pub async fn build<'a>(&mut self, catalog: &mut Catalog, audit: &SemanticAudit<'_>,
                          claims: impl Iterator<Item = &'a SemanticInfo>, question: &str,
                          offline: &[u32]) -> io::Result<ContextUse> {
        let started = Instant::now();
        let mut used = ContextUse { prompt: offline.to_vec(), ..ContextUse::default() };
        let mut observations = String::from("Reviewed observations (human assessments):\n");
        for claim in claims {
            let record = audit.cached_record(catalog, claim).await?;
            let size = record.len() as u64;
            if size > self.binding.max_context_bytes - used.considered_bytes {
                used.byte_limit_reached = true;
                break;
            }
            if size > self.binding.max_total_context_bytes - self.total_context_bytes {
                return Err(invalid("semantic recall exceeds its registered total context-byte budget"));
            }
            self.total_context_bytes += size;
            used.considered_bytes += size;
            used.considered_claims += 1;
            let text = std::str::from_utf8(record).map_err(|_| invalid("private semantic context record is not UTF-8"))?;
            writeln!(&mut observations, "Claim {} review={}", claim.manifest, claim.review_status.as_str())
                .map_err(io::Error::other)?;
            observations.push_str(text);
            observations.push('\n');
            let message = format!("{observations}Question:\n{question}");
            let Some(prompt) = bounded_fresh_query(self.bpe, &self.binding.candidate, &message)? else {
                used.token_limit_reached = true;
                break;
            };
            used.prompt = prompt;
            used.included.push(claim.manifest);
            used.included_bytes += size;
            match claim.review_status {
                ReviewStatus::Supported => used.supported += 1,
                ReviewStatus::Uncertain => used.uncertain += 1,
                ReviewStatus::Disputed => used.disputed += 1,
            }
        }
        used.seconds = started.elapsed().as_secs_f64();
        Ok(used)
    }
}
