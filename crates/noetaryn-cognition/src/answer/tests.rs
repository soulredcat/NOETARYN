// SPDX-License-Identifier: Apache-2.0
//! The derived index against a scan of every entry, and its removals
//! against rebuilds.

use std::collections::BTreeMap;

use noetaryn_store::Digest;
use noetaryn_verify::time::Interval;

use super::grounding::index_terms;
use super::{Indexed, Statement, StatementIndex};
use crate::retrieval::bm25;
use crate::reviewed::ReviewStatus;

/// BM25 over every entry, as the index scored before it held postings: each
/// entry's counts from its own text, each query word once, in word order.
fn scan<'a>(entries: &'a [Statement], query: &str) -> Vec<(&'a Statement, f64)> {
    let mut terms = index_terms(query);
    terms.sort_unstable();
    terms.dedup();
    let counted: Vec<(BTreeMap<String, u64>, u64)> = entries.iter().map(|e| {
        let list = index_terms(&e.indexed_text());
        let mut counts = BTreeMap::new();
        list.iter().for_each(|w| *counts.entry(w.clone()).or_insert(0) += 1);
        (counts, list.len() as u64)
    }).collect();
    let n = entries.len() as f64;
    let average = counted.iter().map(|c| c.1 as f64).sum::<f64>() / n.max(1.0);
    let df: Vec<u64> = terms.iter().map(|t| counted.iter().filter(|c| c.0.contains_key(t)).count() as u64).collect();
    let mut hits: Vec<(&Statement, f64)> = entries.iter().zip(&counted).filter_map(|(e, (counts, length))| {
        let score: f64 = terms.iter().zip(&df).filter_map(|(t, &d)| counts.get(t).map(|&c| bm25(n, d, c, *length, average))).sum();
        (score > 0.0).then_some((e, score))
    }).collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.key().cmp(&b.0.key())));
    hits
}

fn statements() -> Vec<Statement> {
    let names = ["Ada Vosa", "Bote Valai", "Ada Kregu", "Mira Vosa Vosa", "Lin"];
    let relations = ["birth_city", "employer", "major", "home_city"];
    let objects = ["Purumai", "Broupo Works", "the history of Purumai", "Vosa", "Kestrel Works of Lin"];
    (0..40).map(|i: usize| {
        let (subject, relation, object) = (names[i % 5], relations[i % 4], objects[(i * 7) % 5]);
        Statement { manifest: Digest::of(format!("s{i}").as_bytes()), status: ReviewStatus::Supported, subject: subject.into(),
            relation: relation.into(), object: object.into(), validity: Interval::ALWAYS }
    }).collect()
}

fn build<'a>(entries: impl IntoIterator<Item = &'a Statement>) -> StatementIndex {
    let mut index = StatementIndex::default();
    entries.into_iter().for_each(|s| index.insert(s.clone()));
    index
}

#[test]
fn the_index_scores_as_a_scan_and_forgets_what_it_removes() {
    let all = statements();
    let index = build(&all);
    assert_eq!(index, build(all.iter().rev()), "the order of insertion leaves no trace");
    for query in ["Where was Ada Vosa born?", "the employer of Lin", "Vosa Vosa Purumai works", "What is the major?", "weather tomorrow", "of the"] {
        let (want, got) = (scan(&all, query), index.search(query, usize::MAX));
        assert_eq!(want.len(), got.len(), "{query}");
        for (a, b) in want.iter().zip(&got) {
            assert_eq!((a.0.manifest, a.1.to_bits()), (b.0.manifest, b.1.to_bits()), "{query}");
        }
        assert_eq!(index.search(query, 3).len(), want.len().min(3));
    }
    let mut pruned = index.clone();
    let gone: Vec<Digest> = all.iter().step_by(3).map(|s| s.manifest).collect();
    assert!(gone.iter().all(|k| pruned.remove(k)) && !pruned.remove(&gone[0]));
    let kept: Vec<Statement> = all.iter().filter(|s| !gone.contains(&s.manifest)).cloned().collect();
    assert_eq!(pruned, build(&kept), "removal leaves no posting behind and equals a rebuild without the entries");
    let mut replaced = index.clone();
    let changed = Statement { object: "Letubu".into(), ..all[0].clone() };
    replaced.insert(changed.clone());
    let mut rebuilt: Vec<Statement> = all[1..].to_vec();
    rebuilt.push(changed);
    assert_eq!((replaced.len(), &replaced), (all.len(), &build(&rebuilt)), "an entry of the same key is replaced");
}
