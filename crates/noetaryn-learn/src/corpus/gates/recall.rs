// SPDX-License-Identifier: Apache-2.0
//! Synthetic recall for Track A of the neural-memory gate
//! (docs/research/NEURAL-MEMORY.md), as token ids over a vocabulary of the
//! task's own: keys come from the lower half (without token 0), values from
//! the upper half, and an item scores only the positions that carry a
//! target, the token the model must give next.
//!
//! - Multi-query associative recall in the form of Zoology's MQAR (Arora et
//!   al., 2023, arXiv:2312.04927): D key-value pairs, each key once, then a
//!   query region in which the keys come back at even offsets 2g, the gap g
//!   drawn without replacement with probability ∝ (g + 1)^(a − 1), so that
//!   most queries follow the pairs closely; the other positions are random
//!   tokens of the whole vocabulary.
//! - Recall after interference: target pairs of multi-token keys, then
//!   distractor pairs up to a stream length, then every target key again in
//!   random order. Keys are uncorrelated, or correlated: each token is a
//!   shared base token with probability ρ, so two keys agree at a share of
//!   positions near ρ² (the cosine of their positional one-hot codes).

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

/// A sequence and, at each position, the token that must come next, if
/// that position is scored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallItem {
    pub tokens: Vec<u32>,
    pub targets: Vec<Option<u32>>,
}

/// An MQAR task: vocabulary, sequence length, key-value pairs and the
/// power a of the query gaps (Zoology uses 0.01).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mqar {
    pub vocab: u32,
    pub length: usize,
    pub pairs: usize,
    pub power: f64,
}

/// A token of `lo..hi`.
fn token(rng: &mut Rng, lo: u32, hi: u32) -> u32 {
    lo + rng.below(u64::from(hi - lo)) as u32
}

/// `n` distinct tokens of `lo..hi`.
fn distinct(rng: &mut Rng, n: usize, lo: u32, hi: u32) -> Vec<u32> {
    assert!(n <= (hi - lo) as usize, "{n} distinct tokens of {lo}..{hi}");
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let t = token(rng, lo, hi);
        if seen.insert(t) {
            out.push(t);
        }
    }
    out
}

/// Draws an MQAR item.
pub fn mqar(rng: &mut Rng, task: &Mqar) -> RecallItem {
    let (d, n, half) = (task.pairs, task.length, task.vocab / 2);
    assert!(d >= 1 && 4 * d <= n && n % 2 == 0 && (n as u32) < task.vocab, "MQAR needs 4 D ≤ N, N even and below the vocabulary: {task:?}");
    let (keys, values) = (distinct(rng, d, 1, half), distinct(rng, d, half, task.vocab));
    let mut tokens: Vec<u32> = keys.iter().zip(&values).flat_map(|(&k, &v)| [k, v]).collect();
    let mut targets = vec![None; n];
    let space = (n - 2 * d) / 2;
    let mut weight: Vec<f64> = (0..space).map(|g| ((g + 1) as f64).powf(task.power - 1.0)).collect();
    let mut query = vec![None; n - 2 * d];
    for (&k, &v) in keys.iter().zip(&values) {
        let mut u = rng.f64() * weight.iter().sum::<f64>();
        let mut g = weight.iter().rposition(|&w| w > 0.0).expect("a free gap");
        for (i, &w) in weight.iter().enumerate().filter(|&(_, &w)| w > 0.0) {
            if u < w {
                g = i;
                break;
            }
            u -= w;
        }
        weight[g] = 0.0;
        query[2 * g] = Some(k);
        targets[2 * d + 2 * g] = Some(v);
    }
    tokens.extend(query.into_iter().map(|q| q.unwrap_or_else(|| rng.below(u64::from(task.vocab)) as u32)));
    RecallItem { tokens, targets }
}

/// A recall-after-interference task: vocabulary, target pairs, tokens of
/// each key, tokens before the queries, and ρ (0 for uncorrelated keys).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interference {
    pub vocab: u32,
    pub pairs: usize,
    pub key_tokens: usize,
    pub stream: usize,
    pub correlation: f64,
}

/// Draws a recall-after-interference item.
pub fn interference(rng: &mut Rng, task: &Interference) -> RecallItem {
    let (half, k) = (task.vocab / 2, task.key_tokens);
    assert!(task.pairs * (k + 1) <= task.stream && k >= 1, "the target pairs must fit the stream: {task:?}");
    let base: Vec<u32> = (0..k).map(|_| token(rng, 1, half)).collect();
    let mut keys: Vec<Vec<u32>> = Vec::new();
    let draw = |rng: &mut Rng, keys: &[Vec<u32>]| loop {
        let key: Vec<u32> = base.iter().map(|&b| if rng.chance(task.correlation) { b } else { token(rng, 1, half) }).collect();
        if !keys.contains(&key) {
            return key;
        }
    };
    let mut tokens = Vec::with_capacity(task.stream + task.pairs * k);
    let mut values = Vec::with_capacity(task.pairs);
    for _ in 0..task.pairs {
        let key = draw(rng, &keys);
        let value = token(rng, half, task.vocab);
        tokens.extend(&key);
        tokens.push(value);
        keys.push(key);
        values.push(value);
    }
    let mut distractors = keys.clone();
    while tokens.len() + k < task.stream {
        let key = draw(rng, &distractors);
        tokens.extend(&key);
        tokens.push(token(rng, half, task.vocab));
        distractors.push(key);
    }
    while tokens.len() < task.stream {
        tokens.push(rng.below(u64::from(task.vocab)) as u32);
    }
    let mut targets = vec![None; task.stream];
    let mut order: Vec<usize> = (0..task.pairs).collect();
    rng.shuffle(&mut order);
    for i in order {
        tokens.extend(&keys[i]);
        targets.extend(std::iter::repeat_n(None, k - 1));
        targets.push(Some(values[i]));
    }
    RecallItem { tokens, targets }
}
