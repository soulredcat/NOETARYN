// SPDX-License-Identifier: Apache-2.0
//! Semantic statements retrieved for a question, and the replies grounded in
//! them. Statements are ranked by BM25 over their subject, relation and
//! object words with the scoring rule of episodic retrieval; the index is
//! derived from admitted records, held in memory and never stored, so the
//! catalog stays the one authority (docs/research/RETRIEVAL.md).

use std::collections::BTreeMap;

use noetaryn_store::Digest;

use crate::retrieval::{bm25, words};
use crate::reviewed::ReviewStatus;

/// An admitted semantic statement with its current review.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    pub manifest: Digest,
    pub status: ReviewStatus,
    pub subject: String,
    pub relation: String,
    pub object: String,
}

impl Statement {
    /// The statement as one line of text, the relation's underscores read
    /// as spaces.
    pub fn text(&self) -> String {
        format!("{} {} {}", self.subject, self.relation.replace('_', " "), self.object)
    }
}

fn word_list(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    words(text, |w| out.push(w.to_owned()));
    out
}

/// Statements with their word counts and lengths.
#[derive(Debug, Clone, Default)]
pub struct StatementIndex {
    entries: BTreeMap<Digest, (Statement, BTreeMap<String, u64>, u64)>,
}

impl StatementIndex {
    pub fn insert(&mut self, statement: Statement) {
        let list = word_list(&statement.text());
        let mut counts = BTreeMap::new();
        for w in &list {
            *counts.entry(w.clone()).or_insert(0) += 1;
        }
        self.entries.insert(statement.manifest, (statement, counts, list.len() as u64));
    }

    pub fn remove(&mut self, manifest: &Digest) -> bool {
        self.entries.remove(manifest).is_some()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `top` statements sharing words with `query`, by BM25 with each
    /// query word counted once; equal scores are ordered by manifest.
    pub fn search(&self, query: &str, top: usize) -> Vec<(&Statement, f64)> {
        let mut terms = word_list(query);
        terms.sort_unstable();
        terms.dedup();
        let n = self.entries.len() as f64;
        let average = self.entries.values().map(|e| e.2 as f64).sum::<f64>() / n.max(1.0);
        let df: Vec<u64> = terms.iter().map(|t| self.entries.values().filter(|e| e.1.contains_key(t)).count() as u64).collect();
        let mut hits: Vec<(&Statement, f64)> = self
            .entries
            .values()
            .filter_map(|(s, counts, len)| {
                let score: f64 = terms.iter().zip(&df).filter_map(|(t, &d)| counts.get(t).map(|&c| bm25(n, d, c, *len, average))).sum();
                (score > 0.0).then_some((s, score))
            })
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.manifest.cmp(&b.0.manifest)));
        hits.truncate(top);
        hits
    }
}

/// Whether `reply` states what `s` records about a subject `context`
/// names: every object word appears in the reply in order, and the context
/// (the question and the turns it follows up) holds at least half of the
/// subject's words.
pub fn grounded(s: &Statement, context: &str, reply: &str) -> bool {
    let (object, subject) = (word_list(&s.object), word_list(&s.subject));
    let (reply, context) = (word_list(reply), word_list(context));
    let named = subject.iter().filter(|w| context.contains(w)).count();
    !object.is_empty() && 2 * named >= subject.len() && named > 0 && reply.windows(object.len()).any(|w| w == object.as_slice())
}
