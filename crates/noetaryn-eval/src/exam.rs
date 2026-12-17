// SPDX-License-Identifier: Apache-2.0
//! Hidden exams: exposure keys of training shards, exam generation that
//! excludes them, and scoring of a candidate on the exam.

use std::collections::{BTreeMap, HashSet};
use std::io;

use noetaryn_learn::eval::{agreement, language, reasoning_canonical, AnswerInterface, LanguageMetrics, Scorer};
use noetaryn_learn::rng::Rng;
use noetaryn_learn::stats::Proportion;
use noetaryn_learn::synth::{agreement_pair, english_document, example_at, family_of, semantic_key, sentences, AgreementCondition, AgreementPair, Example, Family};
use noetaryn_learn::tokenizer;
use noetaryn_store::tokenshard::TokenShard;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::custody::invalid;
use crate::protocol::ExamSpec;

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

const KEYS_MAGIC: &[u8; 8] = b"NTEXPKEY";

fn sorted(mut v: Vec<u128>) -> Vec<u128> {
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
    reasoning: HashSet<u128>,
    documents: HashSet<u128>,
    sentences: HashSet<u128>,
}

impl ExposureSet {
    pub fn add(&mut self, e: &Exposure) {
        self.reasoning.extend(&e.reasoning);
        self.documents.extend(&e.documents);
        self.sentences.extend(&e.sentences);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exam {
    pub english_test: Vec<String>,
    pub agreement: Vec<AgreementPair>,
    /// Split name → items with canonical answers.
    pub reasoning: BTreeMap<String, Vec<Example>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExamAudit {
    pub english_rejected_exposed: u64,
    pub english_rejected_duplicate: u64,
    /// Fraction of exam English sentences that also occur in training text
    /// (documents are new; short sentences of the small grammar recur).
    pub english_sentence_overlap: f64,
    pub agreement_rejected_exposed: u64,
    pub agreement_rejected_duplicate: u64,
    pub reasoning_rejected_exposed: u64,
    pub reasoning_rejected_duplicate: u64,
}

const CONDITIONS: [AgreementCondition; 3] =
    [AgreementCondition::Simple, AgreementCondition::PrepositionalAttractor, AgreementCondition::RelativeClauseAttractor];

/// Consecutive rejections after which a draw is taken to have exhausted its
/// space.
const MAX_CONSECUTIVE_REJECTIONS: usize = 200_000;

/// Draws until `count` items are accepted; fails if the space runs out.
fn draw<T>(count: usize, what: &str, mut next: impl FnMut() -> Option<T>) -> io::Result<Vec<T>> {
    let mut out = Vec::with_capacity(count);
    let mut misses = 0usize;
    while out.len() < count {
        if let Some(item) = next() {
            out.push(item);
            misses = 0;
        } else {
            misses += 1;
            if misses > MAX_CONSECUTIVE_REJECTIONS {
                return Err(invalid(format!("{what}: only {} of {count} items remain after exclusion; widen the difficulty range", out.len())));
            }
        }
    }
    Ok(out)
}

impl Exam {
    /// Generates the exam from `seed`. No item shares a key with `exposure`
    /// or with another exam item; reasoning items are unique across splits.
    pub fn generate(spec: &ExamSpec, seed: u64, exposure: &ExposureSet) -> io::Result<(Self, ExamAudit)> {
        let mut audit = ExamAudit::default();

        let mut rng = Rng::stream(seed, "english");
        let mut seen = HashSet::new();
        let english_test = draw(spec.english_test_documents, "english", || {
            let doc = english_document(&mut rng);
            let k = key("document", &doc);
            if exposure.documents.contains(&k) {
                audit.english_rejected_exposed += 1;
                None
            } else if !seen.insert(k) {
                audit.english_rejected_duplicate += 1;
                None
            } else {
                Some(doc)
            }
        })?;
        let (mut total, mut overlap) = (0u64, 0u64);
        for s in english_test.iter().flat_map(|d| sentences(d)) {
            total += 1;
            overlap += u64::from(exposure.sentences.contains(&key("sentence", s)));
        }
        audit.english_sentence_overlap = if total == 0 { 0.0 } else { overlap as f64 / total as f64 };

        let mut agreement = Vec::new();
        let mut seen_pairs = HashSet::new();
        for condition in CONDITIONS {
            let mut rng = Rng::stream(seed, &format!("agreement/{condition:?}"));
            agreement.extend(draw(spec.agreement_pairs_per_condition, "agreement", || {
                let (good, bad) = agreement_pair(&mut rng, condition);
                if exposure.sentences.contains(&key("sentence", &good)) || exposure.sentences.contains(&key("sentence", &bad)) {
                    audit.agreement_rejected_exposed += 1;
                    None
                } else if !seen_pairs.insert(good.clone()) {
                    audit.agreement_rejected_duplicate += 1;
                    None
                } else {
                    Some(AgreementPair { condition, grammatical: good, ungrammatical: bad })
                }
            })?);
        }

        let mut reasoning = BTreeMap::new();
        let mut used = HashSet::new();
        for split in &spec.reasoning {
            let mut items = Vec::new();
            for family in Family::ALL {
                let mut rng = Rng::stream(seed, &format!("reasoning/{}/{}", split.split, family.name()));
                items.extend(draw(split.per_family, &format!("{}/{}", split.split, family.name()), || {
                    let e = example_at(&mut rng, family, &split.difficulty);
                    let k = key("reasoning", &semantic_key(&e.prompt).expect("generated prompts are well formed"));
                    if exposure.reasoning.contains(&k) {
                        audit.reasoning_rejected_exposed += 1;
                        None
                    } else if !used.insert(k) {
                        audit.reasoning_rejected_duplicate += 1;
                        None
                    } else {
                        Some(e)
                    }
                })?);
            }
            reasoning.insert(split.split.clone(), items);
        }
        Ok((Self { english_test, agreement, reasoning }, audit))
    }

    /// Longest prompt in tokens, beginning-of-document marker included.
    pub fn longest_prompt(&self) -> usize {
        self.reasoning.values().flatten().map(|e| e.prompt.len() + 1).max().unwrap_or(0)
    }

    /// Canonical serialization; its SHA-256 identifies the exam.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(io::Error::other)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExamMetrics {
    pub english_test: LanguageMetrics,
    pub agreement: BTreeMap<String, Proportion>,
    /// Split → family (and `all`) → exact-match proportion.
    pub reasoning: BTreeMap<String, BTreeMap<String, Proportion>>,
}

/// Scores `scorer` on every part of the exam.
pub fn score<S: Scorer>(scorer: &S, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, threads: usize) -> ExamMetrics {
    ExamMetrics {
        english_test: language(scorer, &exam.english_test, threads),
        agreement: agreement(scorer, &exam.agreement, threads),
        reasoning: exam
            .reasoning
            .iter()
            .map(|(split, items)| (split.clone(), reasoning_canonical(scorer, items, interface, max_answer_tokens, threads)))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::SplitSpec;
    use noetaryn_learn::synth::Difficulty;
    use noetaryn_store::tokenshard::TokenShardWriter;

    fn shard(docs: &[&str]) -> Vec<u8> {
        let mut w = TokenShardWriter::new(Vec::new(), tokenizer::digest(), tokenizer::VOCAB_SIZE as u32).unwrap();
        for d in docs {
            w.push_document(&tokenizer::encode_document(d)).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn exposure_uses_semantic_keys_and_round_trips() {
        let bytes = shard(&["add:73+63=631", "chain:a=7;b=a;?b=a,7", "rev:abc=cba", "The cat sleeps. The dogs run."]);
        let (e, s) = Exposure::of_shard(&bytes).unwrap();
        assert_eq!((s.reasoning_documents, s.english_documents), (3, 1));
        assert_eq!(e.sentences.len(), 2);
        assert!(e.reasoning.binary_search(&key("reasoning", "add:63+73")).is_ok(), "commuted pair is the same problem");
        assert!(e.reasoning.binary_search(&key("reasoning", "chain:a=7;b=a?b")).is_ok());
        assert_eq!(Exposure::from_bytes(&e.to_bytes()).unwrap(), e);
        let mut corrupt = e.to_bytes();
        corrupt.pop();
        assert!(Exposure::from_bytes(&corrupt).is_err());
        assert!(Exposure::of_shard(&shard(&["add:7+8"])).is_err(), "reasoning text without '='");
    }

    #[test]
    fn exam_excludes_exposure_and_is_deterministic() {
        let spec = ExamSpec {
            english_test_documents: 50,
            agreement_pairs_per_condition: 20,
            max_answer_tokens: 16,
            reasoning: vec![
                SplitSpec { split: "iid".into(), per_family: 300, difficulty: Difficulty { reverse_length: [3, 3], add_digits: [1, 2], chain_hops: [1, 2] } },
                SplitSpec { split: "ood".into(), per_family: 50, difficulty: Difficulty { reverse_length: [4, 4], add_digits: [3, 3], chain_hops: [3, 3] } },
            ],
        };
        // Expose every 1- and 2-digit addition with a first operand below 50.
        let mut docs = Vec::new();
        for a in 0..50u64 {
            for b in 0..100u64 {
                docs.push(format!("add:{a}+{b}={}", a + b));
            }
        }
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let (e, _) = Exposure::of_shard(&shard(&refs)).unwrap();
        let mut set = ExposureSet::default();
        set.add(&e);
        let (exam, audit) = Exam::generate(&spec, 42, &set).unwrap();
        assert!(audit.reasoning_rejected_exposed > 0);
        for item in exam.reasoning.values().flatten().filter(|i| i.family == Family::Add) {
            let (a, b) = item.prompt[4..item.prompt.len() - 1].split_once('+').unwrap();
            let (a, b): (u64, u64) = (a.parse().unwrap(), b.parse().unwrap());
            assert!(a.min(b) >= 50 || a.max(b) >= 100, "exposed problem {a}+{b} (either order) in the exam");
            assert_eq!(item.answer, (a + b).to_string());
        }
        let keys: HashSet<String> = exam.reasoning.values().flatten().map(|i| semantic_key(&i.prompt).unwrap()).collect();
        assert_eq!(keys.len(), exam.reasoning.values().map(Vec::len).sum::<usize>(), "unique across splits");
        assert_eq!(exam.english_test.len(), 50);
        assert_eq!(exam.agreement.len(), 60);
        let (again, _) = Exam::generate(&spec, 42, &set).unwrap();
        assert_eq!(exam, again);
        let (other, _) = Exam::generate(&spec, 43, &set).unwrap();
        assert_ne!(exam, other);

        // A space too small for the request fails instead of looping.
        let tiny = ExamSpec { reasoning: vec![SplitSpec { split: "x".into(), per_family: 30_000, difficulty: Difficulty { reverse_length: [1, 1], add_digits: [1, 1], chain_hops: [1, 1] } }], ..spec };
        assert!(Exam::generate(&tiny, 1, &ExposureSet::default()).is_err());
    }
}
