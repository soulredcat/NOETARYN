// SPDX-License-Identifier: Apache-2.0
//! The measured dimensions of a unit (ADMISSION.md, "Unit signals"). Every
//! signal is finite for every input; an empty text measures zero throughout.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::reference::{lm_token, Reference, START};
use crate::text::{sentences, words};
use noetaryn_random::mix;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Signals {
    pub words: u32,
    /// Share of words the reference knows.
    pub coverage: f64,
    /// Contextual information gain: unigram minus bigram bits per word.
    pub gain: f64,
    /// Bigram cross-entropy, bits per word.
    pub cross_entropy: f64,
    /// Share of words inside terminated sentences of at least three words.
    pub structure: f64,
    /// Zstandard bytes per text byte.
    pub compression: f64,
    /// Share of word 4-grams that occur more than once.
    pub repetition: f64,
    /// Total bigram cross-entropy of the text, in bits.
    pub information: f64,
}

fn share(part: f64, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part / whole as f64
    }
}

impl Signals {
    pub(crate) fn measure(reference: &Reference, text: &str, level: u32) -> Self {
        let (mut unigram, mut bigram, mut known, mut structured, mut all) = (0.0, 0.0, 0.0, 0.0, Vec::new());
        for sentence in sentences(text) {
            let words = words(sentence.text);
            if sentence.terminated && words.len() >= 3 {
                structured += words.len() as f64;
            }
            let mut prev = START;
            for &word in &words {
                let token = lm_token(word);
                unigram += reference.unigram_bits(token);
                bigram += reference.bigram_bits(prev, token);
                known += f64::from(u8::from(reference.known(token)));
                prev = token;
            }
            all.extend(words.iter().map(|w| w.hash));
        }
        let compressed = zstd::bulk::compress(text.as_bytes(), level as i32).map_or(text.len(), |c| c.len());
        let mut grams: HashMap<u64, u32> = HashMap::new();
        for window in all.windows(4) {
            *grams.entry(window.iter().fold(0, |h, &w| mix(h ^ w))).or_default() += 1;
        }
        let repeated: u32 = grams.values().filter(|&&n| n > 1).sum();
        let n = all.len();
        Self {
            words: u32::try_from(n).unwrap_or(u32::MAX),
            coverage: share(known, n),
            gain: share(unigram - bigram, n),
            cross_entropy: share(bigram, n),
            structure: share(structured, n),
            compression: share(compressed as f64, text.len()),
            repetition: share(f64::from(repeated), n.saturating_sub(3)),
            information: bigram,
        }
    }

    /// The value of the signal a policy rule names.
    pub(crate) fn get(&self, name: &str) -> f64 {
        match name {
            "coverage" => self.coverage,
            "gain" => self.gain,
            "cross_entropy" => self.cross_entropy,
            "structure" => self.structure,
            "compression" => self.compression,
            "repetition" => self.repetition,
            "information" => self.information,
            _ => unreachable!("policies are validated against the signal names"),
        }
    }
}
