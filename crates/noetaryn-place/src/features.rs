// SPDX-License-Identifier: Apache-2.0
//! Hashed features of a text for the linear baseline placer: the first words
//! and adjacent word pairs, by the admission engine's definition of a word,
//! with every number as one word. They are hashed with a sign into a fixed
//! number of buckets (Weinberger et al., ICML 2009), counted sublinearly and
//! scaled to unit length. The opening of an article names its subject, so
//! the first words suffice and bound the memory of a large fit. Dense
//! features of an encoder are scaled to unit length the same way.

use noetaryn_admission::words;
use noetaryn_random::mix;

/// The hash of every number.
const NUMBER: u64 = 0x6e75_6d62_6572;
const BUCKET_SALT: u64 = 0x7375_626a_6563_7473;
const SIGN_SALT: u64 = 0x7369_676e;

/// Sparse features: (bucket, value), sorted by bucket, of unit length.
pub(crate) fn features(text: &str, buckets: u32, max_words: u32) -> Vec<(u32, f32)> {
    let mut keys: Vec<u64> = vec![];
    let mut prev = None;
    for w in words(text).into_iter().take(max_words as usize) {
        let token = if w.number { NUMBER } else { w.hash };
        keys.push(token);
        if let Some(p) = prev {
            keys.push(mix(p ^ token.rotate_left(17)));
        }
        prev = Some(token);
    }
    keys.sort_unstable();
    let mut counts: Vec<(u32, f64)> = vec![];
    for run in keys.chunk_by(|a, b| a == b) {
        let key = run[0];
        let bucket = (mix(key ^ BUCKET_SALT) % u64::from(buckets)) as u32;
        let sign = if mix(key ^ SIGN_SALT) >> 63 == 0 { 1.0 } else { -1.0 };
        counts.push((bucket, sign * (1.0 + (run.len() as f64).ln())));
    }
    counts.sort_unstable_by_key(|&(b, _)| b);
    let mut merged: Vec<(u32, f64)> = vec![];
    for (b, v) in counts {
        match merged.last_mut() {
            Some((last, total)) if *last == b => *total += v,
            _ => merged.push((b, v)),
        }
    }
    merged.retain(|(_, v)| *v != 0.0);
    let norm = merged.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
    merged.into_iter().map(|(b, v)| (b, (v / norm) as f32)).collect()
}

/// Dense features as the placer reads them: every dimension of `v`, scaled
/// to unit length (all zero stays zero).
pub fn dense(v: &[f64]) -> Vec<(u32, f32)> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let scale = if norm > 0.0 { 1.0 / norm } else { 0.0 };
    v.iter().enumerate().map(|(j, x)| (j as u32, (x * scale) as f32)).collect()
}
