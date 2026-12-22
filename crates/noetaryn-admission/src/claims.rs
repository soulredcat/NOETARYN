// SPDX-License-Identifier: Apache-2.0
//! Canonical claims (ADMISSION.md, "One claim index"). A claim is a sentence
//! of bounded length with enough content words. It has two lexical forms,
//! both built without function words:
//! - its bag: the sorted content words with their numbers, for novelty;
//! - its masked form: the content words in order with every number masked,
//!   whose numbers are the claim's values, for conflict.

use crate::policy::ClaimRules;
use crate::reference::Reference;
use crate::text::{sentences, words};
use noetaryn_random::mix;

pub(crate) const MASK: u64 = 0x6d61_736b_5f5f_5f31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Claim {
    pub bag: u64,
    pub masked: u64,
    pub values: u64,
    pub numbers: u32,
    pub rare: u32,
}

impl Claim {
    /// Whether the claim is specific enough to be checked for conflict.
    pub fn checked(&self, rules: &ClaimRules) -> bool {
        self.numbers > 0 && self.rare >= rules.rare_words
    }
}

pub(crate) fn fold(hashes: impl IntoIterator<Item = u64>) -> u64 {
    hashes.into_iter().fold(0x636c_6169_6d5f_5f31, |h, w| mix(h ^ w))
}

/// The claims of `text`, in order.
pub(crate) fn claims(reference: &Reference, rules: &ClaimRules, text: &str) -> Vec<Claim> {
    let mut out = Vec::new();
    for sentence in sentences(text) {
        let words = words(sentence.text);
        if words.len() < rules.min_words as usize || words.len() > rules.max_words as usize {
            continue;
        }
        let content: Vec<_> = words.iter().filter(|w| w.number || !reference.is_function(w.hash)).collect();
        let named = content.iter().filter(|w| !w.number).count();
        if named < rules.min_content as usize {
            continue;
        }
        let mut bag: Vec<u64> = content.iter().map(|w| w.hash).collect();
        bag.sort_unstable();
        let rare = content
            .iter()
            .filter(|w| !w.number && reference.unigram_bits(w.hash) >= f64::from(rules.rare_word_bits))
            .count();
        out.push(Claim {
            bag: fold(bag),
            masked: fold(content.iter().map(|w| if w.number { MASK } else { w.hash })),
            values: fold(content.iter().filter(|w| w.number).map(|w| w.hash)),
            numbers: (content.len() - named) as u32,
            rare: rare as u32,
        });
    }
    out
}
