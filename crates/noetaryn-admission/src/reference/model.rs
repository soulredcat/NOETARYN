// SPDX-License-Identifier: Apache-2.0
//! The fitted reference model: probabilities, function words and the
//! thresholds a policy's quantiles take on the calibration documents.
//!
//! The unigram is add-half smoothed over its buckets. The bigram backs off
//! to it with a Dirichlet prior: `p(w|v) = (c(v,w) + d p(w)) / (c(v) + d)`.

use serde::{Deserialize, Serialize};

use crate::engine::Kind;
use crate::policy::{Policy, ReferenceParams};
use crate::signals::Signals;
use crate::Result;
use noetaryn_store::Digest;

use super::counts::Counts;

/// The thresholds of one policy, per kind and in the order of its rules.
/// A kind without calibration documents has none and cannot be decided.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub policy: Digest,
    pub documents: [u64; 2],
    pub thresholds: [Option<Vec<f64>>; 2],
}

/// A unit of the reference sample and its caller-supplied draw value.
#[derive(Debug, Clone, Copy)]
pub struct Sample<'a> {
    pub kind: Kind,
    pub text: &'a str,
    pub draw: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub(crate) params: ReferenceParams,
    pub(crate) counts: Counts,
    /// Unigram buckets of the function words, ascending.
    pub(crate) function: Vec<u32>,
    pub(crate) calibration: Calibration,
}

impl Reference {
    /// Fits the model on a reference sample and calibrates `policy` on it. A
    /// sample unit calibrates when `(draw >> 32) mod 1000` is below the
    /// policy's calibration share, and is counted otherwise, so the two parts
    /// are disjoint and depend only on the units' draw values.
    pub fn fit(policy: &Policy, sample: &[Sample]) -> Result<Self> {
        policy.validate()?;
        let calibrates = |s: &&Sample| (s.draw >> 32) % 1000 < u64::from(policy.reference.calibration_per_mille);
        let mut counts = Counts::new(&policy.reference);
        sample.iter().filter(|s| !calibrates(s)).for_each(|s| counts.add(s.text));
        if counts.tokens == 0 {
            return Err("the reference sample holds no words".into());
        }
        let mut order: Vec<u32> = (0..counts.unigram.len() as u32).filter(|&b| counts.unigram[b as usize] > 0).collect();
        order.sort_by_key(|&b| (std::cmp::Reverse(counts.unigram[b as usize]), b));
        let number = counts.unigram_bucket(super::lm_token(crate::text::Word { hash: 0, number: true }));
        let mut function: Vec<u32> = order.into_iter().filter(|&b| b as usize != number)
            .take(policy.reference.function_words as usize).collect();
        function.sort_unstable();
        let mut reference = Self {
            params: policy.reference.clone(),
            counts,
            function,
            calibration: Calibration { policy: policy.digest()?, documents: [0; 2], thresholds: [None, None] },
        };
        let mut measured: [Vec<Signals>; 2] = [vec![], vec![]];
        for s in sample.iter().filter(calibrates) {
            measured[s.kind as usize].push(Signals::measure(&reference, s.text, policy.compression_level));
        }
        for (kind, signals) in measured.iter().enumerate() {
            reference.calibration.documents[kind] = signals.len() as u64;
            if signals.is_empty() {
                continue;
            }
            let thresholds = policy.rules.iter().map(|rule| {
                let mut values: Vec<f64> = signals.iter().map(|s| s.get(&rule.signal)).collect();
                values.sort_by(f64::total_cmp);
                values[rule.per_mille as usize * (values.len() - 1) / 1000]
            });
            reference.calibration.thresholds[kind] = Some(thresholds.collect());
        }
        Ok(reference)
    }

    /// The calibration: the policy it belongs to and its thresholds.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Words counted in the fit.
    pub fn tokens(&self) -> u64 {
        self.counts.tokens
    }

    /// Fails unless the model was fitted and calibrated for `policy`.
    pub(crate) fn check(&self, policy: &Policy) -> Result<()> {
        if self.params != policy.reference || self.calibration.policy != policy.digest()? {
            return Err("the reference model was not calibrated for this policy".into());
        }
        Ok(())
    }

    fn unigram(&self, token: u64) -> (f64, u32) {
        let count = self.counts.unigram[self.counts.unigram_bucket(token)];
        let p = (f64::from(count) + 0.5) / (self.counts.tokens as f64 + 0.5 * self.counts.unigram.len() as f64);
        (p, count)
    }

    /// Self-information of `token` under the unigram, in bits.
    pub(crate) fn unigram_bits(&self, token: u64) -> f64 {
        -self.unigram(token).0.log2()
    }

    /// Cross-entropy of `token` after `prev` under the bigram, in bits.
    pub(crate) fn bigram_bits(&self, prev: u64, token: u64) -> f64 {
        let d = f64::from(self.params.dirichlet);
        let pair = f64::from(self.counts.bigram[self.counts.bigram_bucket(prev, token)]);
        let context = f64::from(self.counts.context[self.counts.unigram_bucket(prev)]);
        -((pair + d * self.unigram(token).0) / (context + d)).log2()
    }

    /// Whether the reference counted `token` often enough to know it.
    pub(crate) fn known(&self, token: u64) -> bool {
        self.unigram(token).1 >= self.params.known_count
    }

    /// Whether the word with identity `hash` is a function word.
    pub(crate) fn is_function(&self, hash: u64) -> bool {
        self.function.binary_search(&(self.counts.unigram_bucket(hash) as u32)).is_ok()
    }

    /// The thresholds of `kind`, in rule order.
    pub(crate) fn thresholds(&self, kind: Kind) -> Result<&[f64]> {
        self.calibration.thresholds[kind as usize].as_deref().ok_or_else(|| "the reference has no calibration for this kind".into())
    }
}
