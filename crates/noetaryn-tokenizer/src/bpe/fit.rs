// SPDX-License-Identifier: Apache-2.0
//! Deterministic BPE fitting. Chunk counts are summed in any order (they are
//! commutative), then merged greedily: each step merges the most frequent
//! adjacent pair, ties going to the smallest pair of token ids. The result
//! depends only on the counts, never on hash order or thread count.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::model::{Bpe, TokenizerError, FIRST_MERGE, MAX_VOCAB};
use super::split::chunks;

/// Number of occurrences of every chunk of a text sample.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ChunkCounts {
    counts: HashMap<Box<[u8]>, u64>,
    bytes: u64,
}

impl ChunkCounts {
    /// Counts the chunks of one text.
    pub fn add(&mut self, text: &str) {
        self.bytes += text.len() as u64;
        chunks(text, |c| {
            if let Some(n) = self.counts.get_mut(c.as_bytes()) {
                *n += 1;
            } else {
                self.counts.insert(c.as_bytes().into(), 1);
            }
        });
    }

    /// Adds the counts of another sample.
    pub fn absorb(&mut self, other: ChunkCounts) {
        self.bytes += other.bytes;
        for (chunk, n) in other.counts {
            *self.counts.entry(chunk).or_default() += n;
        }
    }

    /// Bytes of text counted.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Distinct chunks counted.
    pub fn distinct(&self) -> usize {
        self.counts.len()
    }
}

type Pair = (u32, u32);

struct Word {
    symbols: Vec<u32>,
    count: i64,
}

impl Word {
    fn add_pairs(&self, sign: i64, counts: &mut HashMap<Pair, i64>, changed: &mut HashSet<Pair>) {
        for w in self.symbols.windows(2) {
            *counts.entry((w[0], w[1])).or_default() += sign * self.count;
            if sign > 0 {
                changed.insert((w[0], w[1]));
            }
        }
    }

    fn merge(&mut self, pair: Pair, id: u32) {
        let mut out = Vec::with_capacity(self.symbols.len());
        let mut i = 0;
        while i < self.symbols.len() {
            if i + 1 < self.symbols.len() && (self.symbols[i], self.symbols[i + 1]) == pair {
                out.push(id);
                i += 2;
            } else {
                out.push(self.symbols[i]);
                i += 1;
            }
        }
        self.symbols = out;
    }
}

/// Fits a tokenizer of at most `vocab_size` entries (bytes, special tokens
/// and merges). Fitting stops early when no pair occurs twice.
pub fn fit(sample: &ChunkCounts, vocab_size: u32) -> Result<Bpe, TokenizerError> {
    if !(FIRST_MERGE..=MAX_VOCAB).contains(&vocab_size) {
        return Err(TokenizerError::Invalid(format!("vocab_size must be {FIRST_MERGE}..={MAX_VOCAB}")));
    }
    let mut sorted: Vec<(&[u8], u64)> = sample.counts.iter().map(|(c, n)| (&**c, *n)).collect();
    sorted.sort_unstable();
    let mut words: Vec<Word> = sorted
        .into_iter()
        .map(|(c, n)| Word { symbols: c.iter().map(|&b| u32::from(b)).collect(), count: n as i64 })
        .collect();
    let mut counts: HashMap<Pair, i64> = HashMap::new();
    let mut places: HashMap<Pair, Vec<u32>> = HashMap::new();
    let mut changed = HashSet::new();
    for (i, w) in words.iter().enumerate() {
        w.add_pairs(1, &mut counts, &mut changed);
        for p in w.symbols.windows(2) {
            places.entry((p[0], p[1])).or_default().push(i as u32);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = counts.iter().map(|(&p, &n)| (n, Reverse(p))).collect();
    let mut merges = Vec::new();
    while FIRST_MERGE + (merges.len() as u32) < vocab_size {
        let Some((n, Reverse(pair))) = heap.pop() else { break };
        let current = counts.get(&pair).copied().unwrap_or(0);
        if n != current {
            if current > 0 {
                heap.push((current, Reverse(pair)));
            }
            continue;
        }
        if n < 2 {
            break;
        }
        let id = FIRST_MERGE + merges.len() as u32;
        merges.push(pair);
        let mut at = places.remove(&pair).unwrap_or_default();
        at.sort_unstable();
        at.dedup();
        changed.clear();
        for &w in &at {
            let word = &mut words[w as usize];
            if !word.symbols.windows(2).any(|p| (p[0], p[1]) == pair) {
                continue;
            }
            word.add_pairs(-1, &mut counts, &mut changed);
            word.merge(pair, id);
            word.add_pairs(1, &mut counts, &mut changed);
            for p in word.symbols.windows(2) {
                if p[0] == id || p[1] == id {
                    places.entry((p[0], p[1])).or_default().push(w);
                }
            }
        }
        counts.remove(&pair);
        for p in &changed {
            if let Some(&c) = counts.get(p).filter(|&&c| c > 0) {
                heap.push((c, Reverse(*p)));
            }
        }
    }
    Bpe::new(merges)
}
