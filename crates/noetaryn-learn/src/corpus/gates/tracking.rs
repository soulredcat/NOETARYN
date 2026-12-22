// SPDX-License-Identifier: Apache-2.0
//! Variable tracking for the working-state gate
//! (docs/research/WORKING-STATE.md), in the form of RULER's task (Hsieh et
//! al., 2024, arXiv:2404.06654): chains of assignments hidden in filler
//! text, each chain a value given to a first variable and passed on from
//! variable to variable, then a question for every variable that holds one
//! chain's value. The filler and the wording are this generator's own.
//!
//! Each chain keeps its order and the chains interleave uniformly at
//! random. The answer lists the queried chain's variables in the order of
//! their assignments, so exact match scores it.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

/// Filler sentences, cycled from a random start. None holds a digit or the
/// word `VAR`.
pub const FILLER: [&str; 6] = [
    "The river bends twice before the bridge.",
    "A light wind moves the tall grass.",
    "The market opens early on clear days.",
    "Some birds rest on the old stone wall.",
    "The road climbs slowly toward the hills.",
    "Rain is expected later in the week.",
];

/// Chains, hops per chain (assignments after the first) and the shortest
/// context in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tracking {
    pub chains: usize,
    pub hops: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackItem {
    pub context: String,
    pub question: String,
    pub answer: String,
}

/// `n` distinct names of five capital letters.
fn names(rng: &mut Rng, n: usize) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let name: String = (0..5).map(|_| char::from(b'A' + rng.below(26) as u8)).collect();
        if seen.insert(name.clone()) {
            out.push(name);
        }
    }
    out
}

pub fn track_item(rng: &mut Rng, t: Tracking) -> TrackItem {
    assert!(t.chains >= 1 && t.hops >= 1, "variable tracking needs a chain and a hop");
    let per = t.hops + 1;
    let names = names(rng, t.chains * per);
    let mut values = BTreeSet::new();
    while values.len() < t.chains {
        values.insert(10_000 + rng.below(90_000));
    }
    let mut values: Vec<u64> = values.into_iter().collect();
    rng.shuffle(&mut values);
    let statement = |c: usize, h: usize| match h {
        0 => format!("VAR {} = {}.", names[c * per], values[c]),
        _ => format!("VAR {} = VAR {}.", names[c * per + h], names[c * per + h - 1]),
    };
    let (mut next, mut left) = (vec![0; t.chains], t.chains * per);
    let mut statements = Vec::with_capacity(left);
    while left > 0 {
        let (mut r, mut c) = (rng.below(left as u64) as usize, 0);
        while r >= per - next[c] {
            (r, c) = (r - (per - next[c]), c + 1);
        }
        statements.push(statement(c, next[c]));
        (next[c], left) = (next[c] + 1, left - 1);
    }
    // Every part and the space after it; the joined context has one byte less.
    let mut length: usize = statements.iter().map(|s| s.len() + 1).sum();
    let (start, mut filler) = (rng.below(FILLER.len() as u64) as usize, Vec::new());
    while length <= t.bytes {
        let s = FILLER[(start + filler.len()) % FILLER.len()];
        length += s.len() + 1;
        filler.push(s);
    }
    let mut at: Vec<usize> = (0..statements.len()).map(|_| rng.below(filler.len() as u64 + 1) as usize).collect();
    at.sort_unstable();
    let (mut parts, mut s) = (Vec::with_capacity(statements.len() + filler.len()), 0);
    for gap in 0..=filler.len() {
        while s < statements.len() && at[s] == gap {
            parts.push(statements[s].as_str());
            s += 1;
        }
        if let Some(f) = filler.get(gap) {
            parts.push(f);
        }
    }
    let queried = rng.below(t.chains as u64) as usize;
    TrackItem {
        context: parts.join(" "),
        question: format!("\nQuestion: Which variables hold the value {}?\nAnswer: ", values[queried]),
        answer: names[queried * per..(queried + 1) * per].join(", "),
    }
}
