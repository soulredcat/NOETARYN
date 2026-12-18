// SPDX-License-Identifier: Apache-2.0
//! Generator configuration and the seeded, leakage-audited corpus splits.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

use super::*;

#[allow(clippy::trivially_copy_pass_by_ref)]
pub(super) fn is_false(b: &bool) -> bool {
    !*b
}

pub(super) fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Sizes of every split. Seeds are separate and private. Format options
/// added after G1 are omitted from records when off, so earlier records
/// regenerate byte for byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthConfig {
    pub english_train_bytes: u64,
    pub english_valid_documents: usize,
    pub english_test_documents: usize,
    pub reasoning_train_per_family: usize,
    pub reasoning_test_per_family: usize,
    pub reasoning_ood_per_family: usize,
    pub agreement_pairs_per_condition: usize,
    /// Write addition answers least-significant digit first, so carries are
    /// produced in generation order (absent in G1 records: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub add_answer_lsd_first: bool,
    /// Write chain answers as their lookup trace ([`chain_trace`]) instead
    /// of the value alone (absent in G1 and G1b records: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub chain_answer_trace: bool,
    /// Write chain answers as restated queries ([`chain_queries`]) instead
    /// of the value alone (absent in G1, G1b, R1 and R2 records: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub chain_answer_queries: bool,
    /// Training chain items query 1 to 1 + this many in-distribution chains
    /// at once, answered as consecutive traces ([`training_example`]);
    /// held-out items query one (absent in earlier records: 0).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub chain_extra_queries: u64,
}

impl SynthConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.chain_answer_trace && self.chain_answer_queries {
            return Err("choose one chain answer format: chain_answer_trace or chain_answer_queries".into());
        }
        if self.chain_extra_queries > 0 && !self.chain_answer_trace {
            return Err("chain_extra_queries needs chain_answer_trace".into());
        }
        if self.chain_extra_queries > MAX_EXTRA_QUERIES {
            return Err(format!("chain_extra_queries must be at most {MAX_EXTRA_QUERIES}"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSeeds {
    pub train: u64,
    pub valid: u64,
    pub test: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SplitAudit {
    pub english_train_duplicates_rejected: u64,
    pub english_heldout_rejected_as_seen: u64,
    pub reasoning_train_duplicates_rejected: u64,
    pub reasoning_test_rejected_as_seen: u64,
    pub agreement_rejected_as_seen: u64,
    /// Fraction of held-out English test sentences that also occur somewhere
    /// in training documents (documents are disjoint; short sentences recur).
    pub english_test_sentence_overlap: f64,
    /// Exact cross-split collisions remaining after filtering (must be 0).
    pub collisions: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Corpus {
    pub english_train: Vec<String>,
    pub reasoning_train: Vec<Example>,
    pub english_valid: Vec<String>,
    pub english_test: Vec<String>,
    pub reasoning_test: Vec<Example>,
    pub reasoning_ood: Vec<Example>,
    pub agreement: Vec<AgreementPair>,
    pub audit: SplitAudit,
}

impl Corpus {
    pub fn generate(config: &SynthConfig, seeds: &SplitSeeds) -> Self {
        let mut audit = SplitAudit::default();

        let mut rng = Rng::stream(seeds.train, "english");
        let mut seen_docs = HashSet::new();
        let mut english_train = Vec::new();
        let mut bytes = 0u64;
        while bytes < config.english_train_bytes {
            let doc = english_document(&mut rng);
            if seen_docs.insert(doc.clone()) {
                bytes += doc.len() as u64 + 1;
                english_train.push(doc);
            } else {
                audit.english_train_duplicates_rejected += 1;
            }
        }
        let train_sentences: HashSet<&str> = english_train.iter().flat_map(|d| sentences(d)).collect();

        let heldout = |seed: u64, label: &str, count: usize, audit: &mut SplitAudit, seen: &mut HashSet<String>| {
            let mut rng = Rng::stream(seed, label);
            let mut docs = Vec::with_capacity(count);
            while docs.len() < count {
                let doc = english_document(&mut rng);
                if seen.insert(doc.clone()) {
                    docs.push(doc);
                } else {
                    audit.english_heldout_rejected_as_seen += 1;
                }
            }
            docs
        };
        let english_valid = heldout(seeds.valid, "english", config.english_valid_documents, &mut audit, &mut seen_docs);
        let english_test = heldout(seeds.test, "english", config.english_test_documents, &mut audit, &mut seen_docs);
        let (mut total, mut overlap) = (0u64, 0u64);
        for s in english_test.iter().flat_map(|d| sentences(d)) {
            total += 1;
            overlap += u64::from(train_sentences.contains(s));
        }
        audit.english_test_sentence_overlap = if total == 0 { 0.0 } else { overlap as f64 / total as f64 };

        let mut seen_prompts: HashSet<String> = HashSet::new();
        let mut reasoning_train = Vec::new();
        for family in Family::ALL {
            let mut rng = Rng::stream(seeds.train, family.name());
            let mut made = 0;
            while made < config.reasoning_train_per_family {
                let ex = training_example(&mut rng, family, config);
                if seen_prompts.insert(ex.prompt.clone()) {
                    reasoning_train.push(ex);
                    made += 1;
                } else {
                    audit.reasoning_train_duplicates_rejected += 1;
                }
            }
        }
        let mut heldout_examples = |band: Band, label: &str, count: usize, audit: &mut SplitAudit| {
            let mut out = Vec::new();
            for family in Family::ALL {
                let mut rng = Rng::stream(seeds.test, &format!("{label}/{}", family.name()));
                let mut made = 0;
                while made < count {
                    let ex = configured_example(&mut rng, family, band, config);
                    if seen_prompts.insert(ex.prompt.clone()) {
                        out.push(ex);
                        made += 1;
                    } else {
                        audit.reasoning_test_rejected_as_seen += 1;
                    }
                }
            }
            out
        };
        let reasoning_test = heldout_examples(Band::InDistribution, "iid", config.reasoning_test_per_family, &mut audit);
        let reasoning_ood = heldout_examples(Band::OutOfDistribution, "ood", config.reasoning_ood_per_family, &mut audit);

        let mut agreement = Vec::new();
        let mut seen_pairs = HashSet::new();
        for condition in [
            AgreementCondition::Simple,
            AgreementCondition::PrepositionalAttractor,
            AgreementCondition::RelativeClauseAttractor,
        ] {
            let mut rng = Rng::stream(seeds.test, &format!("agreement/{condition:?}"));
            let mut g = Grammar { rng: &mut rng };
            let mut made = 0;
            while made < config.agreement_pairs_per_condition {
                let (good, bad) = g.agreement_pair(condition);
                if train_sentences.contains(good.as_str()) || train_sentences.contains(bad.as_str()) || !seen_pairs.insert(good.clone()) {
                    audit.agreement_rejected_as_seen += 1;
                    continue;
                }
                agreement.push(AgreementPair { condition, grammatical: good, ungrammatical: bad });
                made += 1;
            }
        }

        let mut corpus = Self {
            english_train,
            reasoning_train,
            english_valid,
            english_test,
            reasoning_test,
            reasoning_ood,
            agreement,
            audit,
        };
        corpus.audit.collisions = corpus.count_collisions();
        corpus
    }

    /// Independent re-check: exact strings shared between training and any
    /// held-out split.
    pub fn count_collisions(&self) -> u64 {
        let train_docs: HashSet<&str> = self.english_train.iter().map(String::as_str).collect();
        let train_sentences: HashSet<&str> = self.english_train.iter().flat_map(|d| sentences(d)).collect();
        let train_prompts: HashSet<&str> = self.reasoning_train.iter().map(|e| e.prompt.as_str()).collect();
        let docs = self.english_valid.iter().chain(&self.english_test).filter(|d| train_docs.contains(d.as_str())).count();
        let valid: HashSet<&str> = self.english_valid.iter().map(String::as_str).collect();
        let valid_test = self.english_test.iter().filter(|d| valid.contains(d.as_str())).count();
        let prompts = self
            .reasoning_test
            .iter()
            .chain(&self.reasoning_ood)
            .filter(|e| train_prompts.contains(e.prompt.as_str()))
            .count();
        let pairs = self
            .agreement
            .iter()
            .filter(|p| train_sentences.contains(p.grammatical.as_str()) || train_sentences.contains(p.ungrammatical.as_str()))
            .count();
        (docs + valid_test + prompts + pairs) as u64
    }

    /// Negative control: the same reasoning training examples with answers
    /// permuted within each family, which destroys the prompt→answer rule
    /// while keeping answer formats and frequencies.
    pub fn shuffled_answer_control(&self, seed: u64) -> Vec<Example> {
        let mut out = self.reasoning_train.clone();
        for family in Family::ALL {
            let idx: Vec<usize> = (0..out.len()).filter(|&i| out[i].family == family).collect();
            let mut answers: Vec<String> = idx.iter().map(|&i| out[i].answer.clone()).collect();
            Rng::stream(seed, &format!("control/{}", family.name())).shuffle(&mut answers);
            for (&i, a) in idx.iter().zip(answers) {
                out[i].answer = a;
            }
        }
        out
    }
}
