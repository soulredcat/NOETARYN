// SPDX-License-Identifier: Apache-2.0
//! Semantic statements and earlier exchanges retrieved for a question, and
//! the replies grounded in statements. Both are ranked by BM25 over their
//! words with the scoring rule of episodic retrieval; the index is
//! derived from admitted records, held in memory and never stored, so the
//! catalog stays the one authority (docs/research/RETRIEVAL.md).

use std::collections::BTreeMap;
use std::io::{self, BufRead};

use noetaryn_store::Digest;
use noetaryn_verify::time::Interval;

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
    /// When the statement holds, in Unix milliseconds.
    pub validity: Interval,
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

/// English function words, which name nothing a statement is about. Among
/// a handful of people with several statements each, a word such as "of"
/// can be rarer than a name and would otherwise outrank it.
const FUNCTION_WORDS: [&str; 48] = [
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
    "in", "into", "is", "me", "my", "of", "on", "or", "so", "tell", "than", "that", "the", "then", "there", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "with", "you",
];

/// The words of `text` an index counts: all but function words.
pub(super) fn index_terms(text: &str) -> Vec<String> {
    word_list(text).into_iter().filter(|w| !FUNCTION_WORDS.contains(&w.as_str())).collect()
}

/// The derived index of a memory: each entry with its length and distinct
/// words, and the postings of every word, the entries holding it with their
/// counts. It is built from admitted records, held in memory only and never
/// stored, so the catalog stays the one authority; removing an entry removes
/// every posting it contributed, so the index equals one built without it.
#[derive(Debug, Clone, PartialEq)]
pub struct TextIndex<T: Indexed> {
    entries: BTreeMap<T::Key, (T, u64, Vec<String>)>,
    postings: BTreeMap<String, BTreeMap<T::Key, u64>>,
    /// The words of every entry.
    words: u64,
}

pub type StatementIndex = TextIndex<Statement>;
pub type ExchangeIndex = TextIndex<Exchange>;

impl<T: Indexed> Default for TextIndex<T> {
    fn default() -> Self {
        Self { entries: BTreeMap::new(), postings: BTreeMap::new(), words: 0 }
    }
}

impl<T: Indexed> TextIndex<T> {
    /// Indexes `entry`, replacing an entry of the same key.
    pub fn insert(&mut self, entry: T) {
        let key = entry.key();
        self.remove(&key);
        let list = index_terms(&entry.indexed_text());
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        for w in &list {
            *counts.entry(w.clone()).or_insert(0) += 1;
        }
        for (term, &count) in &counts {
            self.postings.entry(term.clone()).or_default().insert(key.clone(), count);
        }
        self.words += list.len() as u64;
        self.entries.insert(key, (entry, list.len() as u64, counts.into_keys().collect()));
    }

    /// Removes the entry `key` and every posting it contributed; false if
    /// it is absent.
    pub fn remove(&mut self, key: &T::Key) -> bool {
        let Some((_, length, terms)) = self.entries.remove(key) else { return false };
        for term in terms {
            if let Some(list) = self.postings.get_mut(&term) {
                list.remove(key);
                if list.is_empty() {
                    self.postings.remove(&term);
                }
            }
        }
        self.words -= length;
        true
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `top` entries sharing words other than function words with
    /// `query`, by BM25 with each query word counted once; equal scores are
    /// ordered by key. Each entry adds its words' contributions in the
    /// words' order, so the scores equal a scan of every entry bit for bit.
    pub fn search(&self, query: &str, top: usize) -> Vec<(&T, f64)> {
        let mut terms = index_terms(query);
        terms.sort_unstable();
        terms.dedup();
        let n = self.entries.len() as f64;
        let average = self.words as f64 / n.max(1.0);
        let mut scores: BTreeMap<&T::Key, f64> = BTreeMap::new();
        for term in &terms {
            let Some(list) = self.postings.get(term) else { continue };
            for (key, &count) in list {
                *scores.entry(key).or_insert(0.0) += bm25(n, list.len() as u64, count, self.entries[key].1, average);
            }
        }
        let mut hits: Vec<(&T, f64)> = scores.into_iter().map(|(key, score)| (&self.entries[key].0, score)).collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.key().cmp(&b.0.key())));
        hits.truncate(top);
        hits
    }
}

/// Third-person pronouns, by which a question refers to the subject of the
/// user turn before it.
const BACK_REFERENCES: [&str; 11] = ["he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their"];

/// Whether `question` refers back to the turn before it.
pub fn refers_back(question: &str) -> bool {
    word_list(question).iter().any(|w| BACK_REFERENCES.contains(&w.as_str()))
}

/// The `top` statements framed for a question asked at time `at`, among
/// those that hold then: a statement whose validity has ended or not yet
/// begun is not what memory holds at `at`, so the turn is answered, or
/// declined, without it. A question that refers back is ranked together
/// with the user turn it follows, where its subject is named; any other
/// question is ranked alone, so the turn before cannot dilute a question
/// that names its own subject.
pub fn retrieve<'a>(index: &'a StatementIndex, question: &str, previous: Option<&str>, top: usize, at: i64) -> Vec<&'a Statement> {
    let query = match previous {
        Some(p) if refers_back(question) => format!("{p}\n{question}"),
        _ => question.to_owned(),
    };
    index.search(&query, usize::MAX).into_iter().map(|(s, _)| s).filter(|s| s.validity.contains(at)).take(top).collect()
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
