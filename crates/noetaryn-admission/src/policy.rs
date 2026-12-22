// SPDX-License-Identifier: Apache-2.0
//! The admission policy: a canonical JSON document (RFC 8785, integers only)
//! whose SHA-256 is its identity. A policy states rules as quantiles of the
//! reference sample; the fitted reference model supplies the numbers. A new
//! rule is a new policy, and decisions taken under an old one stay as they are.

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::Result;

pub const POLICY_FORMAT: &str = "noetaryn.admission.policy";

/// The shape of the reference model a policy requires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceParams {
    /// Unigram and context tables hold `2^unigram_log2` buckets.
    pub unigram_log2: u32,
    /// The bigram table holds `2^bigram_log2` buckets.
    pub bigram_log2: u32,
    /// The Dirichlet prior mass of the bigram's unigram back-off.
    pub dirichlet: u32,
    /// The most frequent words of the reference are its function words.
    pub function_words: u32,
    /// A word is known when the reference counted it at least this often.
    pub known_count: u32,
    /// Calibration documents per thousand reference documents.
    pub calibration_per_mille: u32,
}

/// A unit is rejected when `signal` lies below (`min`) or above (`max`) the
/// `per_mille` quantile of the reference calibration documents of its kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub signal: String,
    pub bound: String,
    pub per_mille: u32,
}

/// The claim level: extraction, novelty and conflict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimRules {
    pub min_words: u32,
    pub max_words: u32,
    /// Content words (not function words, not numbers) a claim needs.
    pub min_content: u32,
    /// A content word is rare when its unigram self-information reaches this.
    pub rare_word_bits: u32,
    /// Rare words a numeric claim needs to be checked for conflict.
    pub rare_words: u32,
    /// Units with fewer claims are not judged for novelty.
    pub min_claims: u32,
    /// A unit is redundant when fewer of its claims are new.
    pub novelty_per_mille: u32,
    /// A unit is quarantined when at least this share of its checked numeric
    /// claims conflict with admitted ones.
    pub conflict_per_mille: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub format: String,
    pub format_version: u32,
    pub id: String,
    pub reference: ReferenceParams,
    /// Zstandard level of the compression-ratio signal.
    pub compression_level: u32,
    pub rules: Vec<Rule>,
    pub claims: ClaimRules,
    /// Lowercase phrases that mark machine-generated or boilerplate text.
    pub phrases: Vec<String>,
}

/// The signals a rule may name, in ledger order.
pub(crate) const SIGNALS: [&str; 7] = ["coverage", "gain", "cross_entropy", "structure", "compression", "repetition", "information"];

impl Policy {
    /// Policy `uka-1`, the first policy of the engine (ADR-038).
    pub fn uka1() -> Self {
        let rule = |signal: &str, bound: &str, per_mille| Rule { signal: signal.into(), bound: bound.into(), per_mille };
        Self {
            format: POLICY_FORMAT.into(),
            format_version: 1,
            id: "uka-1".into(),
            reference: ReferenceParams {
                unigram_log2: 21,
                bigram_log2: 23,
                dirichlet: 64,
                function_words: 64,
                known_count: 2,
                calibration_per_mille: 500,
            },
            compression_level: 3,
            rules: vec![
                rule("coverage", "min", 5),
                rule("gain", "min", 5),
                rule("structure", "min", 5),
                rule("compression", "min", 5),
                rule("repetition", "max", 995),
                rule("information", "min", 5),
            ],
            claims: ClaimRules {
                min_words: 4,
                max_words: 80,
                min_content: 3,
                rare_word_bits: 16,
                rare_words: 2,
                min_claims: 4,
                novelty_per_mille: 250,
                conflict_per_mille: 500,
            },
            phrases: ["may refer to:", "enable javascript", "accept all cookies", "as an ai language model"]
                .map(String::from)
                .into(),
        }
    }

    /// Fails unless every field is in range and every rule names a signal.
    pub fn validate(&self) -> Result<()> {
        let r = &self.reference;
        let c = &self.claims;
        let ok = self.format == POLICY_FORMAT
            && self.format_version == 1
            && !self.id.trim().is_empty()
            && (10..=26).contains(&r.unigram_log2)
            && (10..=28).contains(&r.bigram_log2)
            && r.dirichlet > 0
            && r.function_words > 0
            && r.known_count > 0
            && (1..1000).contains(&r.calibration_per_mille)
            && (1..=22).contains(&self.compression_level)
            && c.min_words > 0
            && c.min_words <= c.max_words
            && c.min_content > 0
            && c.min_claims > 0
            && c.novelty_per_mille <= 1000
            && (1..=1000).contains(&c.conflict_per_mille)
            && self.phrases.iter().all(|p| !p.is_empty() && p.to_lowercase() == *p)
            && self.rules.iter().all(|rule| {
                SIGNALS.contains(&rule.signal.as_str()) && ["min", "max"].contains(&rule.bound.as_str()) && rule.per_mille <= 1000
            });
        if !ok {
            return Err(format!("admission policy {:?} is out of range", self.id).into());
        }
        Ok(())
    }

    /// The canonical bytes of the policy.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        Ok(canonical::to_canonical_vec(self)?)
    }

    /// Parses canonical bytes only.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let policy: Self = canonical::from_canonical_slice(bytes)?;
        policy.validate()?;
        Ok(policy)
    }

    /// The policy's identity: the SHA-256 of its canonical bytes.
    pub fn digest(&self) -> Result<Digest> {
        Ok(Digest::of(&self.canonical_bytes()?))
    }
}
