// SPDX-License-Identifier: Apache-2.0
//! Semantic keys of training material and the exposure sets that exams
//! must exclude.

use std::collections::HashSet;
use std::io;

use noetaryn_learn::corpus::synth::{family_of, semantic_key, sentences};
use noetaryn_learn::corpus::tokenizer;
use noetaryn_store::formats::tokenshard::TokenShard;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::custody::invalid;

/// 128-bit key of a text in a domain (first half of its SHA-256).
pub fn key(domain: &str, text: &str) -> u128 {
    let mut bytes = Vec::with_capacity(domain.len() + 1 + text.len());
    bytes.extend_from_slice(domain.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(text.as_bytes());
    let d = Digest::of(&bytes);
    let mut first = [0u8; 16];
    first.copy_from_slice(&d.as_bytes()[..16]);
    u128::from_le_bytes(first)
}

/// What a training shard exposes, as sorted, distinct keys.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Exposure {
    /// [`semantic_key`] of every reasoning prompt.
    pub reasoning: Vec<u128>,
    /// Every English document.
    pub documents: Vec<u128>,
    /// Every English sentence.
    pub sentences: Vec<u128>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExposureSummary {
    pub shard_sha256: String,
    pub shard_bytes: u64,
    pub documents: u64,
    pub reasoning_documents: u64,
    pub english_documents: u64,
    pub distinct_reasoning_keys: u64,
    pub distinct_documents: u64,
    pub distinct_sentences: u64,
}

pub(super) const KEYS_MAGIC: &[u8; 8] = b"NTEXPKEY";

pub(super) fn sorted(mut v: Vec<u128>) -> Vec<u128> {
    v.sort_unstable();
    v.dedup();
    v
}

impl Exposure {
    /// Keys of every document of a NOETARYN token shard. Reasoning documents
    /// (`rev:`, `add:`, `chain:`) contribute the semantic key of their prompt
    /// (the text up to the last `=`), whatever their answer format; all other
    /// documents count as English.
    pub fn of_shard(bytes: &[u8]) -> io::Result<(Self, ExposureSummary)> {
        let shard = TokenShard::parse(bytes).map_err(|e| invalid(format!("not a token shard: {e}")))?;
        if shard.tokenizer != tokenizer::digest() {
            return Err(invalid("shard uses a different tokenizer"));
        }
        let (mut reasoning, mut documents, mut sents) = (Vec::new(), Vec::new(), Vec::new());
        let (mut n_reasoning, mut n_english) = (0u64, 0u64);
        for doc in 0..shard.document_count {
            let text = tokenizer::decode(&shard.document(doc));
            if family_of(&text).is_some() {
                let prompt = text.rfind('=').map(|i| &text[..=i]).ok_or_else(|| invalid(format!("document {doc}: reasoning text without '='")))?;
                let k = semantic_key(prompt).ok_or_else(|| invalid(format!("document {doc}: malformed reasoning prompt")))?;
                reasoning.push(key("reasoning", &k));
                n_reasoning += 1;
            } else {
                documents.push(key("document", &text));
                sents.extend(sentences(&text).map(|s| key("sentence", s)));
                n_english += 1;
            }
        }
        let exposure = Self { reasoning: sorted(reasoning), documents: sorted(documents), sentences: sorted(sents) };
        let summary = ExposureSummary {
            shard_sha256: Digest::of(bytes).to_hex(),
            shard_bytes: bytes.len() as u64,
            documents: shard.document_count,
            reasoning_documents: n_reasoning,
            english_documents: n_english,
            distinct_reasoning_keys: exposure.reasoning.len() as u64,
            distinct_documents: exposure.documents.len() as u64,
            distinct_sentences: exposure.sentences.len() as u64,
        };
        Ok((exposure, summary))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 16 * (self.reasoning.len() + self.documents.len() + self.sentences.len()));
        out.extend_from_slice(KEYS_MAGIC);
        for list in [&self.reasoning, &self.documents, &self.sentences] {
            out.extend_from_slice(&(list.len() as u64).to_le_bytes());
        }
        for list in [&self.reasoning, &self.documents, &self.sentences] {
            for k in list {
                out.extend_from_slice(&k.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> io::Result<Self> {
        let bad = || invalid("corrupt exposure key file");
        if b.len() < 32 || &b[..8] != KEYS_MAGIC {
            return Err(bad());
        }
        let count = |i: usize| -> io::Result<usize> {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[8 + 8 * i..16 + 8 * i]);
            usize::try_from(u64::from_le_bytes(a)).map_err(|_| bad())
        };
        let counts = [count(0)?, count(1)?, count(2)?];
        let total: usize = counts.iter().try_fold(0usize, |acc, &c| acc.checked_add(c)).ok_or_else(bad)?;
        if b.len() != 32 + total.checked_mul(16).ok_or_else(bad)? {
            return Err(bad());
        }
        let mut at = 32;
        let mut lists = Vec::new();
        for c in counts {
            let list: Vec<u128> = b[at..at + 16 * c]
                .chunks_exact(16)
                .map(|ch| {
                    let mut a = [0u8; 16];
                    a.copy_from_slice(ch);
                    u128::from_le_bytes(a)
                })
                .collect();
            if list.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad());
            }
            at += 16 * c;
            lists.push(list);
        }
        let sentences = lists.pop().ok_or_else(bad)?;
        let documents = lists.pop().ok_or_else(bad)?;
        let reasoning = lists.pop().ok_or_else(bad)?;
        Ok(Self { reasoning, documents, sentences })
    }
}

/// Union of the exposures of every excluded shard.
#[derive(Debug, Default)]
pub struct ExposureSet {
    pub(super) reasoning: HashSet<u128>,
    pub(super) documents: HashSet<u128>,
    pub(super) sentences: HashSet<u128>,
}

impl ExposureSet {
    pub fn add(&mut self, e: &Exposure) {
        self.reasoning.extend(&e.reasoning);
        self.documents.extend(&e.documents);
        self.sentences.extend(&e.sentences);
    }
}
