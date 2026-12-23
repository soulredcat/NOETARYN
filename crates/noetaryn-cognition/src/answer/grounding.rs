// SPDX-License-Identifier: Apache-2.0
//! Semantic statements and earlier exchanges retrieved for a question, and
//! the replies grounded in statements. Both are ranked by BM25 over their
//! words with the scoring rule of episodic retrieval; the index is
//! derived from admitted records, held in memory and never stored, so the
//! catalog stays the one authority (docs/research/RETRIEVAL.md).

use std::collections::BTreeMap;
use std::io::{self, BufRead};

use noetaryn_store::Digest;

use crate::conversation::{visit_record, RecordTurn};
use crate::retrieval::{bm25, words};
use crate::reviewed::ReviewStatus;

/// What a text index holds: a key that orders equal scores, and the text
/// its words are counted from.
pub trait Indexed {
    type Key: Ord + Clone;
    fn key(&self) -> Self::Key;
    fn indexed_text(&self) -> String;
}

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

impl Indexed for Statement {
    type Key = Digest;
    fn key(&self) -> Digest {
        self.manifest
    }
    fn indexed_text(&self) -> String {
        self.text()
    }
}

/// A user turn and the reply to it, the `turn`th exchange of an admitted
/// episode. It recalls what was said, not what is true.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exchange {
    pub episode: Digest,
    pub turn: u32,
    pub user: String,
    pub assistant: String,
}

impl Indexed for Exchange {
    type Key = (Digest, u32);
    fn key(&self) -> (Digest, u32) {
        (self.episode, self.turn)
    }
    fn indexed_text(&self) -> String {
        format!("{}\n{}", self.user, self.assistant)
    }
}

/// The exchanges of an admitted episode, whose record must verify as
/// `record`; a user turn left without a reply is not an exchange.
pub fn exchanges(episode: Digest, record: Digest, reader: impl BufRead, max_line_bytes: usize) -> io::Result<Vec<Exchange>> {
    let (mut out, mut user) = (Vec::new(), None);
    let summary = visit_record(reader, max_line_bytes, |turn| {
        match turn {
            RecordTurn::User { text, .. } => user = Some(text.clone()),
            RecordTurn::Assistant { text, .. } => {
                if let Some(user) = user.take() {
                    let turn = u32::try_from(out.len()).map_err(io::Error::other)?;
                    out.push(Exchange { episode, turn, user, assistant: text.clone() });
                }
            }
        }
        Ok(())
    })?;
    if summary.record_sha256 != record {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "the episode's record differs from its admitted identity"));
    }
    Ok(out)
}

fn word_list(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    words(text, |w| out.push(w.to_owned()));
    out
}

/// Entries with their word counts and lengths.
#[derive(Debug, Clone)]
pub struct TextIndex<T: Indexed> {
    entries: BTreeMap<T::Key, (T, BTreeMap<String, u64>, u64)>,
}

pub type StatementIndex = TextIndex<Statement>;
pub type ExchangeIndex = TextIndex<Exchange>;

impl<T: Indexed> Default for TextIndex<T> {
    fn default() -> Self {
        Self { entries: BTreeMap::new() }
    }
}

impl<T: Indexed> TextIndex<T> {
    pub fn insert(&mut self, entry: T) {
        let list = word_list(&entry.indexed_text());
        let mut counts = BTreeMap::new();
        for w in &list {
            *counts.entry(w.clone()).or_insert(0) += 1;
        }
        self.entries.insert(entry.key(), (entry, counts, list.len() as u64));
    }

    pub fn remove(&mut self, key: &T::Key) -> bool {
        self.entries.remove(key).is_some()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `top` entries sharing words with `query`, by BM25 with each
    /// query word counted once; equal scores are ordered by key.
    pub fn search(&self, query: &str, top: usize) -> Vec<(&T, f64)> {
        let mut terms = word_list(query);
        terms.sort_unstable();
        terms.dedup();
        let n = self.entries.len() as f64;
        let average = self.entries.values().map(|e| e.2 as f64).sum::<f64>() / n.max(1.0);
        let df: Vec<u64> = terms.iter().map(|t| self.entries.values().filter(|e| e.1.contains_key(t)).count() as u64).collect();
        let mut hits: Vec<(&T, f64)> = self
            .entries
            .values()
            .filter_map(|(entry, counts, len)| {
                let score: f64 = terms.iter().zip(&df).filter_map(|(t, &d)| counts.get(t).map(|&c| bm25(n, d, c, *len, average))).sum();
                (score > 0.0).then_some((entry, score))
            })
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.key().cmp(&b.0.key())));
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
