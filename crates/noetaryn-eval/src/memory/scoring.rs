// SPDX-License-Identifier: Apache-2.0
//! Evaluate the shared lexical engine and observation-order control over a
//! fixed record set. Retain aggregates and resource measures only.

use std::collections::BTreeMap;
use std::io;
use std::time::Instant;

use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_store::Digest;
use serde::Serialize;

use super::exam::{MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery, MAX_RECORD_BYTES};

#[derive(Debug, Default, Serialize)]
struct ClassMetrics {
    queries: u64,
    relevant_hits: u64,
    nonempty_results: u64,
    relevant_hit_rate: Option<Proportion>,
    nonempty_rate: Option<Proportion>,
    mean_recall: Option<f64>,
    mean_precision: Option<f64>,
    mean_reciprocal_rank: Option<f64>,
}

impl ClassMetrics {
    fn add(&mut self, query: &RetrievalQuery, returned: &[Digest]) {
        self.queries += 1;
        self.nonempty_results += u64::from(!returned.is_empty());
        if query.class == QueryClass::Absent {
            return;
        }
        let count = returned.iter().filter(|digest| query.relevant.contains(digest)).count();
        self.relevant_hits += u64::from(count > 0);
        *self.mean_recall.get_or_insert(0.0) += count as f64 / query.relevant.len() as f64;
        *self.mean_precision.get_or_insert(0.0) += count as f64 / returned.len().max(1) as f64;
        let reciprocal_rank = returned.iter().position(|digest| query.relevant.contains(digest))
            .map_or(0.0, |rank| 1.0 / (rank + 1) as f64);
        *self.mean_reciprocal_rank.get_or_insert(0.0) += reciprocal_rank;
    }

    fn finish(&mut self, class: QueryClass) {
        self.relevant_hit_rate = (class != QueryClass::Absent).then(|| Proportion::new(self.relevant_hits, self.queries));
        self.nonempty_rate = Some(Proportion::new(self.nonempty_results, self.queries));
        let n = self.queries as f64;
        for mean in [&mut self.mean_recall, &mut self.mean_precision, &mut self.mean_reciprocal_rank].into_iter().flatten() {
            *mean /= n;
        }
    }
}

#[derive(Debug, Default, Serialize)]
struct RetrievalMetrics {
    classes: BTreeMap<QueryClass, ClassMetrics>,
    records_scanned: u64,
    bytes_scanned: u64,
    seconds: f64,
}

#[derive(Debug, Serialize)]
pub struct MemoryEvaluation {
    record_count: usize,
    query_count: usize,
    available_records: usize,
    preparation_seconds: f64,
    lexical: RetrievalMetrics,
    observation_order: RetrievalMetrics,
    macro_mrr_gain: f64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

/// The measurements of a single retrieval invocation, before comparing
/// the returned identities with independent relevance judgments.
#[derive(Debug)]
pub(super) struct RankedResults {
    pub identities: Vec<Digest>,
    pub records_scanned: u64,
    pub bytes_scanned: u64,
    pub seconds: f64,
}

impl RetrievalMetrics {
    fn add(&mut self, query: &RetrievalQuery, result: RankedResults) {
        self.seconds += result.seconds;
        self.records_scanned += result.records_scanned;
        self.bytes_scanned += result.bytes_scanned;
        self.classes.entry(query.class).or_default().add(query, &result.identities);
    }
}

/// Both ranking paths use the same judgments, aggregate metrics and rules.
#[derive(Debug)]
pub(super) struct MemoryComparison {
    record_count: usize,
    available_records: usize,
    preparation_seconds: f64,
    query_count: usize,
    lexical: RetrievalMetrics,
    order: RetrievalMetrics,
}

impl MemoryComparison {
    pub fn new(record_count: usize, available_records: usize, preparation_seconds: f64) -> Self {
        Self { record_count, available_records, preparation_seconds, query_count: 0,
            lexical: RetrievalMetrics::default(), order: RetrievalMetrics::default() }
    }

    pub fn add(&mut self, query: &RetrievalQuery, lexical: RankedResults, order: RankedResults) {
        self.query_count += 1;
        self.lexical.add(query, lexical);
        self.order.add(query, order);
    }

    pub fn finish(mut self, protocol: &MemoryProtocol) -> MemoryEvaluation {
        for metrics in [&mut self.lexical, &mut self.order] {
            for (&class, values) in &mut metrics.classes {
                values.finish(class);
            }
        }
        let direct = &self.lexical.classes[&QueryClass::Direct];
        let paraphrase = &self.lexical.classes[&QueryClass::Paraphrase];
        let absent = &self.lexical.classes[&QueryClass::Absent];
        let mrr_gain = (direct.mean_reciprocal_rank.unwrap_or_default() + paraphrase.mean_reciprocal_rank.unwrap_or_default()
            - self.order.classes[&QueryClass::Direct].mean_reciprocal_rank.unwrap_or_default()
            - self.order.classes[&QueryClass::Paraphrase].mean_reciprocal_rank.unwrap_or_default()) / 2.0;
        let rules = BTreeMap::from([
            ("direct_recall", direct.mean_recall.unwrap_or_default() >= protocol.minimum_direct_recall),
            ("paraphrase_recall", paraphrase.mean_recall.unwrap_or_default() >= protocol.minimum_paraphrase_recall),
            ("absent_hit_rate", absent.nonempty_results as f64 / absent.queries as f64 <= protocol.maximum_absent_hit_rate),
            ("mrr_gain", mrr_gain >= protocol.minimum_mrr_gain),
        ]);
        MemoryEvaluation { record_count: self.record_count, query_count: self.query_count,
            available_records: self.available_records, preparation_seconds: self.preparation_seconds,
            lexical: self.lexical, observation_order: self.order, macro_mrr_gain: mrr_gain,
            accepted: rules.values().all(|passed| *passed), rules }
    }
}

pub fn evaluate_memory(protocol: &MemoryProtocol, exam: &MemoryExam) -> io::Result<MemoryEvaluation> {
    let started = Instant::now();
    let records = exam.prepared(protocol)?;
    let mut comparison = MemoryComparison::new(exam.records.len(), records.len(), started.elapsed().as_secs_f64());
    let bytes_scanned = records.iter().map(|record| record.bytes.len() as u64).sum();
    for query in &exam.queries {
        let started = Instant::now();
        let scanner = query.lexical_query()?;
        let terms = records.iter().map(|record| scanner.scan(record.digest, record.digest,
            record.bytes, MAX_RECORD_BYTES)).collect::<io::Result<Vec<_>>>()?;
        let hits = scanner.rank(&terms)?.into_iter().take(protocol.top).map(|hit| hit.episode).collect();
        let lexical = RankedResults { identities: hits, records_scanned: records.len() as u64, bytes_scanned,
            seconds: started.elapsed().as_secs_f64() };
        let order = observation_order(records.iter().map(|record| record.digest), protocol.top);
        comparison.add(query, lexical, order);
    }
    Ok(comparison.finish(protocol))
}

/// Query-independent control using the same available records and output limit.
pub(super) fn observation_order(records: impl Iterator<Item = Digest>, top: usize) -> RankedResults {
    let started = Instant::now();
    let identities = records.take(top).collect();
    RankedResults { identities, records_scanned: 0, bytes_scanned: 0, seconds: started.elapsed().as_secs_f64() }
}
