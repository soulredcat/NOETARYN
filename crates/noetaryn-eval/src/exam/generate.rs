// SPDX-License-Identifier: Apache-2.0
//! Seeded exam generation with exposure exclusion.

use std::collections::{BTreeMap, HashSet};
use std::io;

use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::corpus::synth::{agreement_pair, english_document, example_at, semantic_key, sentences, AgreementPair, Example, Family};
use serde::{Deserialize, Serialize};

use crate::custody::invalid;
use crate::protocol::ExamSpec;

use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exam {
    pub english_test: Vec<String>,
    pub agreement: Vec<AgreementPair>,
    /// Split name → items with canonical answers.
    pub reasoning: BTreeMap<String, Vec<Example>>,
    /// Condition → the working-state gate's prompts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub working_state: BTreeMap<String, Vec<TurnPrompt>>,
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

/// Consecutive rejections after which a draw is taken to have exhausted its
/// space.
pub(super) const MAX_CONSECUTIVE_REJECTIONS: usize = 200_000;

/// Draws until `count` items are accepted; fails if the space runs out.
pub(super) fn draw<T>(count: usize, what: &str, mut next: impl FnMut() -> Option<T>) -> io::Result<Vec<T>> {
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
        for &condition in &spec.agreement_conditions {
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
        let working_state = spec.working_state.as_ref().map(|w| turns::generate_turns(w, seed)).unwrap_or_default();
        Ok((Self { english_test, agreement, reasoning, working_state }, audit))
    }

    /// Longest prompt in tokens, beginning-of-document marker included.
    pub fn longest_prompt(&self) -> usize {
        let turns = self.working_state.values().flatten().map(|p| p.prompt.len() + 1);
        self.reasoning.values().flatten().map(|e| e.prompt.len() + 1).chain(turns).max().unwrap_or(0)
    }

    /// Canonical serialization; its SHA-256 identifies the exam.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(io::Error::other)
    }
}
