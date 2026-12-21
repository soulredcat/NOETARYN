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

#[derive(Debug, Serialize)]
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

pub fn evaluate_memory(protocol: &MemoryProtocol, exam: &MemoryExam) -> io::Result<MemoryEvaluation> {
    let started = Instant::now();
    let records = exam.prepared(protocol)?;
    let preparation_seconds = started.elapsed().as_secs_f64();
    let mut lexical = RetrievalMetrics { classes: BTreeMap::new(), records_scanned: 0, bytes_scanned: 0, seconds: 0.0 };
    let mut order = RetrievalMetrics { classes: BTreeMap::new(), records_scanned: 0, bytes_scanned: 0, seconds: 0.0 };
    for query in &exam.queries {
        let started = Instant::now();
        let scanner = query.lexical_query()?;
        let terms = records.iter().map(|record| scanner.scan(record.digest, record.digest,
            record.bytes, MAX_RECORD_BYTES)).collect::<io::Result<Vec<_>>>()?;
        let hits: Vec<_> = scanner.rank(&terms)?.into_iter().take(protocol.top).map(|hit| hit.episode).collect();
        lexical.seconds += started.elapsed().as_secs_f64();
        lexical.records_scanned += records.len() as u64;
        lexical.bytes_scanned += records.iter().map(|record| record.bytes.len() as u64).sum::<u64>();
        lexical.classes.entry(query.class).or_default().add(query, &hits);

        let started = Instant::now();
        let baseline: Vec<_> = records.iter().take(protocol.top).map(|record| record.digest).collect();
        order.seconds += started.elapsed().as_secs_f64();
        order.classes.entry(query.class).or_default().add(query, &baseline);
    }
    for metrics in [&mut lexical, &mut order] {
        for (&class, values) in &mut metrics.classes {
            values.finish(class);
        }
    }
    let direct = &lexical.classes[&QueryClass::Direct];
    let paraphrase = &lexical.classes[&QueryClass::Paraphrase];
    let absent = &lexical.classes[&QueryClass::Absent];
    let mrr_gain = (direct.mean_reciprocal_rank.unwrap_or_default() + paraphrase.mean_reciprocal_rank.unwrap_or_default()
        - order.classes[&QueryClass::Direct].mean_reciprocal_rank.unwrap_or_default()
        - order.classes[&QueryClass::Paraphrase].mean_reciprocal_rank.unwrap_or_default()) / 2.0;
    let rules = BTreeMap::from([
        ("direct_recall", direct.mean_recall.unwrap_or_default() >= protocol.minimum_direct_recall),
        ("paraphrase_recall", paraphrase.mean_recall.unwrap_or_default() >= protocol.minimum_paraphrase_recall),
        ("absent_hit_rate", absent.nonempty_results as f64 / absent.queries as f64 <= protocol.maximum_absent_hit_rate),
        ("mrr_gain", mrr_gain >= protocol.minimum_mrr_gain),
    ]);
    Ok(MemoryEvaluation { record_count: exam.records.len(), query_count: exam.queries.len(),
        available_records: records.len(), preparation_seconds, lexical, observation_order: order, macro_mrr_gain: mrr_gain,
        accepted: rules.values().all(|passed| *passed), rules })
}
