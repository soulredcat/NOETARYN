// SPDX-License-Identifier: Apache-2.0
//! Deterministic lexical BM25 for episodic retrieval, in two forms with one
//! scoring rule. The scan control retains only query-term counts and episode
//! identities. `LexicalIndex` is derived data (docs/research/RETRIEVAL.md,
//! "Design decisions"): built from admitted records, held in memory only and
//! never stored, so the catalog stays the one authority; removing an episode
//! removes every posting it contributed, and searching it scores exactly as
//! a scan of the same episodes. Admission and access remain the caller's
//! concern.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead};

use noetaryn_store::Digest;
use noetaryn_store::identity::digest::StreamHasher;
use serde::Serialize;

use crate::conversation::{visit_record, RecordTurn};
use crate::message::{CognitiveMessage, Representation};

pub const EPISODIC_COMPONENT: &str = "episodic-memory";
const MAX_QUERY_TERMS: usize = 256;
const K1: f64 = 1.2;
const B: f64 = 0.75;

#[derive(Debug, Clone)]
pub struct LexicalQuery {
    terms: BTreeMap<String, usize>,
    identity: Digest,
}

#[derive(Debug)]
pub struct EpisodeTerms {
    query: Digest,
    episode: Digest,
    words: u64,
    counts: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RetrievalHit {
    pub episode: Digest,
    pub score: f64,
    pub matched_terms: usize,
}

pub(crate) fn words(text: &str, mut visit: impl FnMut(&str)) {
    let mut word = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() {
            word.extend(character.to_lowercase());
        } else if !word.is_empty() {
            visit(&word);
            word.clear();
        }
    }
    if !word.is_empty() {
        visit(&word);
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl LexicalQuery {
    pub fn new(message: CognitiveMessage<'_>) -> io::Result<Self> {
        let Representation::Text { text } = message.route(EPISODIC_COMPONENT)? else {
            return Err(invalid("episodic lexical search accepts text"));
        };
        let mut terms = BTreeSet::new();
        words(&text, |word| {
            if terms.len() <= MAX_QUERY_TERMS { terms.insert(word.to_owned()); }
        });
        if terms.is_empty() || terms.len() > MAX_QUERY_TERMS {
            return Err(invalid("query must contain 1..=256 distinct alphanumeric terms"));
        }
        let mut hasher = StreamHasher::new();
        for term in &terms {
            hasher.update(term.as_bytes());
            hasher.update(&[0]);
        }
        Ok(Self { terms: terms.into_iter().enumerate().map(|(index, term)| (term, index)).collect(), identity: hasher.finish().0 })
    }

    /// Scan an admitted episode. Accumulate only the frequency of requested
    /// terms, and discard the result if the complete record does not verify.
    pub fn scan(&self, episode: Digest, record: Digest, reader: impl BufRead, max_line_bytes: usize) -> io::Result<EpisodeTerms> {
        let mut counts = vec![0u64; self.terms.len()];
        let length = verified_words(record, reader, max_line_bytes, |word| {
            if let Some(&index) = self.terms.get(word) {
                counts[index] += 1;
            }
        })?;
        Ok(EpisodeTerms { query: self.identity, episode, words: length, counts })
    }

    /// Score the supplied, bounded episode set using standard BM25. Repeated
    /// query terms are counted once; equal scores are ordered by digest.
    pub fn rank(&self, documents: &[EpisodeTerms]) -> io::Result<Vec<RetrievalHit>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        if documents.iter().any(|doc| doc.query != self.identity) {
            return Err(invalid("episode frequencies belong to another query"));
        }
        let n = documents.len() as f64;
        let average = documents.iter().map(|doc| doc.words as f64).sum::<f64>() / n;
        if average == 0.0 {
            return Ok(Vec::new());
        }
        let mut frequencies = vec![0u64; self.terms.len()];
        for doc in documents {
            for (df, &count) in frequencies.iter_mut().zip(&doc.counts) {
                *df += u64::from(count > 0);
            }
        }
        let mut scores: Vec<_> = documents.iter().filter_map(|doc| {
            let mut score = 0.0;
            let mut matched_terms = 0;
            for (&df, &count) in frequencies.iter().zip(&doc.counts) {
                if count > 0 {
                    score += bm25(n, df, count, doc.words, average);
                    matched_terms += 1;
                }
            }
            (matched_terms > 0).then_some(RetrievalHit { episode: doc.episode, score, matched_terms })
        }).collect();
        sort_hits(&mut scores);
        Ok(scores)
    }
}

/// Visit every word of a record, which must verify as the admitted one;
/// returns the number of words.
fn verified_words(record: Digest, reader: impl BufRead, max_line_bytes: usize, mut visit: impl FnMut(&str)) -> io::Result<u64> {
    let mut length = 0u64;
    let report = visit_record(reader, max_line_bytes, |turn| {
        let text = match turn { RecordTurn::User { text, .. } | RecordTurn::Assistant { text, .. } => text };
        words(text, |word| {
            length += 1;
            visit(word);
        });
        Ok(())
    })?;
    if report.record_sha256 != record || !report.complete_pairs || !report.timestamps_complete || !report.timestamps_monotonic {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "episode search record differs from its verified admission"));
    }
    Ok(length)
}

/// One term's BM25 contribution: `n` documents of `average` words, `df` of
/// them containing the term, `count` times in this one of `words` words.
pub(crate) fn bm25(n: f64, df: u64, count: u64, words: u64, average: f64) -> f64 {
    let normalizer = K1 * (1.0 - B + B * words as f64 / average);
    let tf = count as f64;
    let idf = (1.0 + (n - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
    idf * tf * (K1 + 1.0) / (tf + normalizer)
}

/// Highest score first; equal scores by digest.
fn sort_hits(hits: &mut [RetrievalHit]) {
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.episode.cmp(&b.episode)));
}

/// Postings of admitted episodes: term, then episode, then count.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LexicalIndex {
    words: BTreeMap<Digest, u64>,
    postings: BTreeMap<String, BTreeMap<Digest, u64>>,
}

impl LexicalIndex {
    /// Index one admitted episode, verifying its record as a scan does.
    pub fn insert(&mut self, episode: Digest, record: Digest, reader: impl BufRead, max_line_bytes: usize) -> io::Result<()> {
        if self.words.contains_key(&episode) {
            return Err(invalid("episode is already indexed"));
        }
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        let length = verified_words(record, reader, max_line_bytes, |word| *counts.entry(word.to_owned()).or_default() += 1)?;
        for (term, count) in counts {
            self.postings.entry(term).or_default().insert(episode, count);
        }
        self.words.insert(episode, length);
        Ok(())
    }

    /// Remove an episode and every posting it contributed; false if absent.
    pub fn remove(&mut self, episode: &Digest) -> bool {
        if self.words.remove(episode).is_none() {
            return false;
        }
        self.postings.retain(|_, list| {
            list.remove(episode);
            !list.is_empty()
        });
        true
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// The indexed episodes, in digest order.
    pub fn episodes(&self) -> impl Iterator<Item = &Digest> {
        self.words.keys()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The deletion audit: whether any part of the index still names `episode`.
    pub fn mentions(&self, episode: &Digest) -> bool {
        self.words.contains_key(episode) || self.postings.values().any(|list| list.contains_key(episode))
    }

    /// The identity of the contents, independent of the order of insertion.
    pub fn identity(&self) -> Digest {
        let mut hasher = StreamHasher::new();
        for (episode, length) in &self.words {
            hasher.update(episode.to_hex().as_bytes());
            hasher.update(&length.to_le_bytes());
        }
        for (term, list) in &self.postings {
            hasher.update(term.as_bytes());
            hasher.update(&[0]);
            for (episode, count) in list {
                hasher.update(episode.to_hex().as_bytes());
                hasher.update(&count.to_le_bytes());
            }
        }
        hasher.finish().0
    }

    /// BM25 over every indexed episode, bit for bit as `LexicalQuery::rank`
    /// scores scans of the same episodes: each episode adds its terms'
    /// contributions in the same order.
    pub fn search(&self, query: &LexicalQuery) -> Vec<RetrievalHit> {
        let n = self.words.len() as f64;
        let average = self.words.values().map(|&w| w as f64).sum::<f64>() / n;
        if self.words.is_empty() || average == 0.0 {
            return Vec::new();
        }
        let mut scores: BTreeMap<Digest, (f64, usize)> = BTreeMap::new();
        for term in query.terms.keys() {
            let Some(list) = self.postings.get(term) else { continue };
            for (episode, &count) in list {
                let entry = scores.entry(*episode).or_insert((0.0, 0));
                entry.0 += bm25(n, list.len() as u64, count, self.words[episode], average);
                entry.1 += 1;
            }
        }
        let mut hits: Vec<RetrievalHit> = scores.into_iter().map(|(episode, (score, matched_terms))| RetrievalHit { episode, score, matched_terms }).collect();
        sort_hits(&mut hits);
        hits
    }
}
