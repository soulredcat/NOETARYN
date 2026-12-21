// SPDX-License-Identifier: Apache-2.0
//! Native snapshot retrieval and bounded historical prompt preparation.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::Serialize;

use crate::custody::invalid;

use super::evidence::RetentionCatalog;
use super::protocol::PersistentRetentionBinding;
use super::super::catalog::{CatalogMemoryEvaluation, CatalogMemoryExam, CatalogScan};
use super::super::exam::QueryClass;
use super::super::recall::context::{ContextMeasurements, ContextMetrics, RecallContext};
use super::super::scoring::MemoryComparison;

#[derive(Debug, Serialize)]
pub(super) struct GrowthMetrics {
    returned_additions: u64,
    included_additions: u64,
    pub positive_retrieval_hit: Proportion,
    positive_context_hit: Proportion,
    retrieval_hit_by_class: BTreeMap<QueryClass, Proportion>,
    context_hit_by_class: BTreeMap<QueryClass, Proportion>,
}

#[derive(Default)]
struct GrowthCounts {
    returned: u64,
    included: u64,
    retrieval: BTreeMap<QueryClass, (u64, u64)>,
    context: BTreeMap<QueryClass, (u64, u64)>,
}

impl GrowthCounts {
    fn add(&mut self, class: QueryClass, returned: usize, included: usize) {
        self.returned += returned as u64;
        self.included += included as u64;
        let retrieval = self.retrieval.entry(class).or_default();
        retrieval.0 += u64::from(returned > 0);
        retrieval.1 += 1;
        let context = self.context.entry(class).or_default();
        context.0 += u64::from(included > 0);
        context.1 += 1;
    }

    fn finish(self) -> GrowthMetrics {
        let positives = |counts: &BTreeMap<QueryClass, (u64, u64)>| {
            let (yes, total) = counts.iter().filter(|(class, _)| **class != QueryClass::Absent)
                .fold((0, 0), |(yes, total), (_, (y, n))| (yes + y, total + n));
            Proportion::new(yes, total)
        };
        GrowthMetrics { returned_additions: self.returned, included_additions: self.included,
            positive_retrieval_hit: positives(&self.retrieval), positive_context_hit: positives(&self.context),
            retrieval_hit_by_class: self.retrieval.into_iter().map(|(class, (yes, total))| (class, Proportion::new(yes, total))).collect(),
            context_hit_by_class: self.context.into_iter().map(|(class, (yes, total))| (class, Proportion::new(yes, total))).collect() }
    }
}

pub(super) struct PreparedStage {
    pub ranking: CatalogMemoryEvaluation,
    pub context: ContextMetrics,
    pub growth: GrowthMetrics,
    pub prompts: Vec<Vec<u32>>,
    pub replay_bytes: u64,
    pub scanned_bytes: u64,
    pub reserved_positions: u64,
}

pub(super) struct StageBudget<'a> {
    pub binding: &'a PersistentRetentionBinding,
    pub bpe: &'a Bpe,
    pub old: &'a BTreeSet<Digest>,
    pub offline: &'a [Vec<u32>],
    pub replay_bytes: u64,
    pub positions: u64,
}

impl StageBudget<'_> {
    pub async fn prepare(&mut self, source: &RetentionCatalog<'_>, exam: &CatalogMemoryExam) -> io::Result<PreparedStage> {
        let started = Instant::now();
        let b = self.binding;
        let p = &b.candidate;
        let scan = CatalogScan::prepare(source.catalog, &b.catalog, exam).await?;
        let mut comparison = MemoryComparison::new(exam.records.len(), scan.prefix.len(), started.elapsed().as_secs_f64());
        let mut context = RecallContext { catalog: source.catalog, cas: Arc::clone(&source.cas), scan: &scan, candidate: p, bpe: self.bpe,
            max_history_bytes: b.max_history_bytes, max_total_replay_bytes: b.max_total_replay_bytes, total_replay_bytes: self.replay_bytes };
        let mut measurements = ContextMeasurements::default();
        let mut growth = GrowthCounts::default();
        let mut prompts = Vec::with_capacity(exam.queries.len());
        let mut positions = 0u64;
        for (query, offline) in exam.queries.iter().zip(self.offline) {
            let lexical = scan.rank(source.catalog, Arc::clone(&source.cas), query).await?;
            let order = scan.order();
            let history = context.history(&lexical.identities, &query.query, offline.len()).await?;
            let reserved = (history.prompt.len() + p.max_answer_tokens) as u64;
            positions += reserved;
            self.positions += reserved;
            if self.positions > p.max_total_positions {
                return Err(invalid("persistent retention exceeds its registered total position budget"));
            }
            let returned = lexical.identities.iter().filter(|id| !self.old.contains(id)).count();
            let included = history.included.iter().filter(|id| !self.old.contains(id)).count();
            growth.add(query.class, returned, included);
            measurements.add(query, &history);
            comparison.add(query, lexical, order);
            prompts.push(history.prompt);
        }
        let replay_bytes = context.total_replay_bytes - self.replay_bytes;
        self.replay_bytes = context.total_replay_bytes;
        let scanned_bytes = scan.prefix.iter().map(|entry| entry.bytes).sum::<u64>() * exam.queries.len() as u64;
        let ranking = scan.finish(comparison, exam, &b.catalog)?;
        Ok(PreparedStage { ranking, context: measurements.finish(), growth: growth.finish(), prompts, replay_bytes, scanned_bytes,
            reserved_positions: positions })
    }
}
