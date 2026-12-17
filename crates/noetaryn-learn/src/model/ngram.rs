// SPDX-License-Identifier: Apache-2.0
//! Byte n-gram language model with interpolated Witten-Bell smoothing: the
//! classical baseline a neural model must beat. It sees at most `order - 1`
//! previous tokens, so it cannot resolve dependencies longer than that.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::corpus::tokenizer::{BOS, VOCAB_SIZE};

pub const MAX_ORDER: usize = 7;

/// Multiplicative hasher for integer keys (data is local and trusted, so
/// flooding resistance is not needed; lookups dominate run time).
#[derive(Debug, Default, Clone, Copy)]
pub struct IntHasher(u64);

impl Hasher for IntHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(26) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(u64::from(v));
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<IntHasher>>;

/// Up to six 9-bit tokens packed below the context length (bits 60-63).
fn context_key(ctx: &[u32]) -> u64 {
    debug_assert!(ctx.len() < MAX_ORDER);
    ctx.iter().fold(0u64, |k, &t| k << 9 | u64::from(t)) | (ctx.len() as u64) << 60
}

#[derive(Debug, Clone)]
pub struct NGram {
    order: usize,
    counts: Map<(u64, u16), u32>,
    /// (total continuations, distinct continuation types) per context.
    contexts: Map<u64, (u32, u32)>,
}

impl NGram {
    pub fn new(order: usize) -> Self {
        assert!((1..=MAX_ORDER).contains(&order), "order {order} outside 1..={MAX_ORDER}");
        Self { order, counts: Map::default(), contexts: Map::default() }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// Counts every prediction in a token document (`[BOS, ...]`).
    pub fn observe(&mut self, doc: &[u32]) {
        for i in 1..doc.len() {
            let next = doc[i] as u16;
            for k in 0..self.order.min(i + 1) {
                let key = context_key(&doc[i - k..i]);
                let c = self.counts.entry((key, next)).or_insert(0);
                *c += 1;
                let new_type = *c == 1;
                let s = self.contexts.entry(key).or_insert((0, 0));
                s.0 += 1;
                s.1 += u32::from(new_type);
            }
        }
    }

    pub fn contexts(&self) -> usize {
        self.contexts.len()
    }

    /// P(next | history), using the last `order - 1` history tokens.
    pub fn prob(&self, history: &[u32], next: u32) -> f64 {
        let mut p = 1.0 / VOCAB_SIZE as f64;
        let longest = (self.order - 1).min(history.len());
        for k in 0..=longest {
            let key = context_key(&history[history.len() - k..]);
            if let Some(&(total, types)) = self.contexts.get(&key) {
                let c = self.counts.get(&(key, next as u16)).copied().unwrap_or(0);
                p = (f64::from(c) + f64::from(types) * p) / f64::from(total + types);
            } else {
                break;
            }
        }
        p
    }

    /// Summed -log2 P of `doc[score_from..]` given everything before it.
    pub fn bits(&self, doc: &[u32], score_from: usize) -> (f64, usize) {
        let mut bits = 0.0;
        for i in score_from.max(1)..doc.len() {
            bits -= self.prob(&doc[..i], doc[i]).log2();
        }
        (bits, doc.len().saturating_sub(score_from.max(1)))
    }

    /// Greedy continuation until BOS (end of document) or `max_new` tokens.
    pub fn generate_greedy(&self, prompt: &[u32], max_new: usize) -> Vec<u32> {
        let mut seq = prompt.to_vec();
        let start = seq.len();
        for _ in 0..max_new {
            let next = (0..VOCAB_SIZE as u32)
                .map(|t| (t, self.prob(&seq, t)))
                .fold((0, f64::NEG_INFINITY), |best, (t, p)| if p > best.1 { (t, p) } else { best })
                .0;
            if next == BOS {
                break;
            }
            seq.push(next);
        }
        seq.split_off(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::tokenizer::encode_document;

    #[test]
    fn probabilities_normalize_and_learn() {
        let mut m = NGram::new(4);
        for _ in 0..50 {
            m.observe(&encode_document("abcabcabd"));
        }
        for history in [&encode_document("ab")[..], &encode_document("zzq")[..], &[BOS][..]] {
            let total: f64 = (0..VOCAB_SIZE as u32).map(|t| m.prob(history, t)).sum();
            assert!((total - 1.0).abs() < 1e-9, "{total}");
        }
        assert!(m.prob(&encode_document("ab"), u32::from(b'c')) > 0.5);
        // "cab" is followed by 'c' and 'd' equally; the shorter context "ab"
        // prefers 'c' (2 of 3), so interpolation breaks the tie toward 'c'.
        assert_eq!(crate::corpus::tokenizer::decode(&m.generate_greedy(&encode_document("abca"), 5)), "bcabc");
        assert_ne!(context_key(&[1, 2]), context_key(&[0, 1, 2]));
        assert_ne!(context_key(&[]), context_key(&[0]));
    }
}
