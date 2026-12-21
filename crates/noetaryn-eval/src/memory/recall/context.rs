// SPDX-License-Identifier: Apache-2.0
//! Read-only retrieval history assembly under byte and token ceilings.

use std::collections::BTreeMap;
use std::io::{self, BufReader, Read};
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::Catalog;
use noetaryn_cognition::working::WorkingContext;
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_store::{Digest, ObjectStore};
use noetaryn_tokenizer::bpe::Bpe;
use serde::Serialize;

use crate::custody::invalid;

use super::super::catalog::{CatalogMemoryRecord, CatalogScan};
use super::super::exam::{QueryClass, RetrievalQuery, MAX_RECORD_BYTES};
use super::super::frozen::append_query;
use super::super::frozen::FrozenContextSpec;

#[derive(Debug, Default)]
pub(in crate::memory) struct HistoryUse {
    pub prompt: Vec<u32>,
    pub included: Vec<Digest>,
    included_bytes: u64,
    read_records: u64,
    read_bytes: u64,
    byte_limit_reached: bool,
    token_limit_reached: bool,
    seconds: f64,
}

#[derive(Debug, Default, Serialize)]
pub(in crate::memory) struct ContextMetrics {
    pub queries_with_history: u64,
    pub records_read: u64,
    pub bytes_read: u64,
    pub records_included: u64,
    pub bytes_included: u64,
    pub byte_limit_stops: u64,
    pub token_limit_stops: u64,
    pub relevant_context: BTreeMap<QueryClass, Proportion>,
    pub preparation_seconds: f64,
}

#[derive(Debug, Default)]
pub(in crate::memory) struct ContextMeasurements {
    metrics: ContextMetrics,
    positives: BTreeMap<QueryClass, (u64, u64)>,
}

impl ContextMeasurements {
    pub fn add(&mut self, query: &RetrievalQuery, history: &HistoryUse) {
        let metrics = &mut self.metrics;
        metrics.queries_with_history += u64::from(!history.included.is_empty());
        metrics.records_read += history.read_records;
        metrics.bytes_read += history.read_bytes;
        metrics.records_included += history.included.len() as u64;
        metrics.bytes_included += history.included_bytes;
        metrics.byte_limit_stops += u64::from(history.byte_limit_reached);
        metrics.token_limit_stops += u64::from(history.token_limit_reached);
        metrics.preparation_seconds += history.seconds;
        if query.class != QueryClass::Absent {
            let count = self.positives.entry(query.class).or_default();
            count.0 += u64::from(history.included.iter().any(|id| query.relevant.contains(id)));
            count.1 += 1;
        }
    }

    pub fn finish(mut self) -> ContextMetrics {
        self.metrics.relevant_context = self.positives.into_iter().map(|(class, (yes, total))|
            (class, Proportion::new(yes, total))).collect();
        self.metrics
    }
}

/// The same verified catalog read, transcript replay and ordered context
/// assembly is used by both retrieval and observation-order histories.
pub(in crate::memory) struct RecallContext<'a> {
    pub catalog: &'a Catalog,
    pub cas: Arc<dyn ObjectStore>,
    pub scan: &'a CatalogScan<'a>,
    pub candidate: &'a FrozenContextSpec,
    pub max_history_bytes: u64,
    pub max_total_replay_bytes: u64,
    pub bpe: &'a Bpe,
    pub total_replay_bytes: u64,
}

impl RecallContext<'_> {
    pub fn offline(&self, query: &str) -> io::Result<Vec<u32>> {
        let p = self.candidate;
        append_query(WorkingContext::new(p.tokenizer, self.bpe.vocab_size(), p.context_tokens)?, self.bpe, p, query)
    }

    pub async fn history(&mut self, identities: &[Digest], query: &str, offline_tokens: usize) -> io::Result<HistoryUse> {
        let started = Instant::now();
        let p = self.candidate;
        // The offline prompt already includes BOS and the new query's role
        // boundaries. Reserve the full answer and the closing marker.
        let mut history_room = p.context_tokens.checked_sub(offline_tokens + p.max_answer_tokens + 1)
            .ok_or_else(|| invalid("query exceeds its reserved working context"))?;
        let mut context = WorkingContext::new(p.tokenizer, self.bpe.vocab_size(), p.context_tokens)?;
        let mut used = HistoryUse::default();
        for identity in identities {
            if history_room == 0 {
                used.token_limit_reached = true;
                break;
            }
            let entry = self.scan.prefix.iter().find(|entry| &entry.manifest == identity)
                .ok_or_else(|| invalid("history identity is outside the sealed scan prefix"))?;
            if entry.bytes > self.max_history_bytes - used.read_bytes {
                used.byte_limit_reached = true;
                break;
            }
            if entry.bytes > self.max_total_replay_bytes - self.total_replay_bytes {
                return Err(invalid("catalog recall exceeds its registered total replay-byte budget"));
            }
            self.total_replay_bytes += entry.bytes;
            used.read_bytes += entry.bytes;
            used.read_records += 1;
            let reader = self.catalog.open_episode(Arc::clone(&self.cas), identity).await
                .map_err(|_| invalid("private catalog history access failed"))?;
            // Verify the whole serialized record while bounding retained tokens
            // by the remaining history capacity, including its leading BOS.
            let (history, summary) = WorkingContext::replay_bounded(self.bpe, (history_room + 1).max(5), entry.record,
                BufReader::new(reader.take(entry.bytes + 1)), MAX_RECORD_BYTES)
                .map_err(|_| invalid("private catalog history failed verified replay"))?;
            let current = self.catalog.episode_info(identity).await
                .map_err(|_| invalid("private catalog history access recheck failed"))?;
            if summary.record_bytes != entry.bytes || !current.active || CatalogMemoryRecord::from(&current) != *entry {
                return Err(invalid("private catalog history changed or lost access during replay"));
            }
            let Some(history) = history else {
                used.token_limit_reached = true;
                break;
            };
            let tokens = history.pending().len() - 1;
            if tokens > history_room {
                used.token_limit_reached = true;
                break;
            }
            context.append_history(&history)?;
            history_room -= tokens;
            used.included.push(*identity);
            used.included_bytes += entry.bytes;
        }
        used.prompt = append_query(context, self.bpe, p, query)?;
        used.seconds = started.elapsed().as_secs_f64();
        Ok(used)
    }
}
