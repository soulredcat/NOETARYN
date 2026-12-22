// SPDX-License-Identifier: Apache-2.0
//! Needles in a haystack for the test-time adaptation gate
//! (docs/research/TEST-TIME-ADAPTATION.md), in the form of RULER's
//! multi-key, multi-value and multi-query needles (Hsieh et al., 2024,
//! arXiv:2404.06654), with near-duplicate distractors: keys one letter away
//! from a queried key, each with a code of its own, so a reader that
//! matches keys loosely answers wrongly. The wording is this generator's
//! own and the filler is variable tracking's.
//!
//! Keys are pronounceable letter strings, consonant then vowel three times.
//! A distractor changes one letter of a queried key to another letter of the
//! same kind. The answer lists, per queried key in the question's order,
//! the key's codes in the order they appear.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::FILLER;
use crate::support::rng::Rng;

const CONSONANTS: &[u8] = b"bdfgklmnprstvz";
const VOWELS: &[u8] = b"aeiou";

/// Keys with needles, codes per key, keys queried, distractors per queried
/// key, and the shortest context in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Needles {
    pub keys: usize,
    pub values: usize,
    pub queries: usize,
    pub distractors: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeedleItem {
    pub context: String,
    pub question: String,
    pub answer: String,
}

/// The letters that may stand at position `i` of a key.
fn letters(i: usize) -> &'static [u8] {
    if i.is_multiple_of(2) { CONSONANTS } else { VOWELS }
}

fn key(rng: &mut Rng) -> Vec<u8> {
    (0..6).map(|i| letters(i)[rng.below(letters(i).len() as u64) as usize]).collect()
}

/// `key` with one letter changed to another of the same kind.
fn near(rng: &mut Rng, key: &[u8]) -> Vec<u8> {
    let i = rng.below(6) as usize;
    let mut out = key.to_vec();
    while out[i] == key[i] {
        out[i] = letters(i)[rng.below(letters(i).len() as u64) as usize];
    }
    out
}

pub fn needle_item(rng: &mut Rng, n: Needles) -> NeedleItem {
    assert!(n.queries >= 1 && n.queries <= n.keys && n.values >= 1, "needles need queried keys and codes");
    let mut taken = BTreeSet::new();
    let mut fresh = |rng: &mut Rng, make: &mut dyn FnMut(&mut Rng) -> Vec<u8>| loop {
        let k = make(rng);
        if taken.insert(k.clone()) {
            break String::from_utf8(k).expect("ASCII letters");
        }
    };
    let keys: Vec<String> = (0..n.keys).map(|_| fresh(rng, &mut key)).collect();
    let mut codes = BTreeSet::new();
    let mut code = |rng: &mut Rng| loop {
        let c = 1_000_000 + rng.below(9_000_000);
        if codes.insert(c) {
            break c;
        }
    };
    let mut needles: Vec<(String, u64)> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        for _ in 0..if i < n.queries { n.values } else { 1 } {
            needles.push((k.clone(), code(rng)));
        }
    }
    for k in &keys[..n.queries] {
        for _ in 0..n.distractors {
            let d = fresh(rng, &mut |rng: &mut Rng| near(rng, k.as_bytes()));
            needles.push((d, code(rng)));
        }
    }
    rng.shuffle(&mut needles);
    let sentences: Vec<String> = needles.iter().map(|(k, c)| format!("The code for {k} is {c}.")).collect();
    let mut length: usize = sentences.iter().map(|s| s.len() + 1).sum();
    let (start, mut filler) = (rng.below(FILLER.len() as u64) as usize, Vec::new());
    while length <= n.bytes {
        let s = FILLER[(start + filler.len()) % FILLER.len()];
        length += s.len() + 1;
        filler.push(s);
    }
    let mut at: Vec<usize> = (0..sentences.len()).map(|_| rng.below(filler.len() as u64 + 1) as usize).collect();
    at.sort_unstable();
    let (mut parts, mut s) = (Vec::new(), 0);
    for gap in 0..=filler.len() {
        while s < sentences.len() && at[s] == gap {
            parts.push(sentences[s].as_str());
            s += 1;
        }
        if let Some(f) = filler.get(gap) {
            parts.push(f);
        }
    }
    let mut queried: Vec<&String> = keys[..n.queries].iter().collect();
    rng.shuffle(&mut queried);
    let names: Vec<&str> = queried.iter().map(|k| k.as_str()).collect();
    let answer = queried
        .iter()
        .map(|k| format!("{k}: {}", needles.iter().filter(|(n, _)| n == *k).map(|(_, c)| c.to_string()).collect::<Vec<_>>().join(", ")))
        .collect::<Vec<_>>()
        .join("; ");
    NeedleItem { context: parts.join(" "), question: format!("\nQuestion: What are the codes for {}?\nAnswer: ", names.join(" and ")), answer }
}
