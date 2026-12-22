// SPDX-License-Identifier: Apache-2.0
//! Exact counts of the reference model: unigrams, bigram contexts and
//! bigrams in fixed-size hashed tables. Counting is sequential and integer,
//! so the same texts always give the same tables.

use crate::policy::ReferenceParams;
use crate::text::{sentences, words, Word};
use noetaryn_random::mix;

/// The context of a sentence's first word.
pub(crate) const START: u64 = 0x7374_6172_745f_5f31;
/// Every number is one token of the language model; its value is a claim's.
const NUMBER: u64 = 0x6e75_6d62_6572_5f31;

/// The language-model token of a word.
pub(crate) fn lm_token(word: Word) -> u64 {
    if word.number {
        NUMBER
    } else {
        word.hash
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Counts {
    pub unigram_log2: u32,
    pub bigram_log2: u32,
    pub unigram: Vec<u32>,
    pub context: Vec<u32>,
    pub bigram: Vec<u32>,
    pub tokens: u64,
}

impl Counts {
    pub fn new(p: &ReferenceParams) -> Self {
        Self {
            unigram_log2: p.unigram_log2,
            bigram_log2: p.bigram_log2,
            unigram: vec![0; 1 << p.unigram_log2],
            context: vec![0; 1 << p.unigram_log2],
            bigram: vec![0; 1 << p.bigram_log2],
            tokens: 0,
        }
    }

    pub fn unigram_bucket(&self, token: u64) -> usize {
        (mix(token) >> (64 - self.unigram_log2)) as usize
    }

    pub fn bigram_bucket(&self, prev: u64, token: u64) -> usize {
        (mix(mix(prev) ^ token.rotate_left(29)) >> (64 - self.bigram_log2)) as usize
    }

    /// Counts every sentence of `text`.
    pub fn add(&mut self, text: &str) {
        for sentence in sentences(text) {
            let mut prev = START;
            for word in words(sentence.text) {
                let token = lm_token(word);
                let (u, c, b) = (self.unigram_bucket(token), self.unigram_bucket(prev), self.bigram_bucket(prev, token));
                self.unigram[u] = self.unigram[u].saturating_add(1);
                self.context[c] = self.context[c].saturating_add(1);
                self.bigram[b] = self.bigram[b].saturating_add(1);
                self.tokens += 1;
                prev = token;
            }
        }
    }
}
