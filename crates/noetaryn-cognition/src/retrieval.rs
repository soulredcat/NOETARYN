// SPDX-License-Identifier: Apache-2.0
//! Deterministic lexical BM25 for episodic retrieval: the scan control,
//! which retains only query-term counts and episode identities, and the
//! scoring rule that the derived index of the chat's memory shares
//! (`answer::TextIndex`). Admission and access remain the caller's concern.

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
