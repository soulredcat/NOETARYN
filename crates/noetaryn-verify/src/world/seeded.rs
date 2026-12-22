// SPDX-License-Identifier: Apache-2.0
//! Seeded random numbers for the claim world: SplitMix64 (Steele, Lea and
//! Flood, OOPSLA 2014), with independent streams named by a label, so that
//! training items and the evaluator's exams draw from separate seeds and a
//! world reproduces from its seed alone; and the draw of a wording among a
//! kind's training or held-out templates.

use serde::{Deserialize, Serialize};

/// A SplitMix64 stream.
#[derive(Clone, Debug)]
pub struct Seeded(u64);

impl Seeded {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The stream of `seed` named `label` (its FNV-1a hash mixed into the seed).
    pub fn stream(seed: u64, label: &str) -> Self {
        let hash = label.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        let mut s = Self(seed ^ hash);
        s.next_u64();
        s
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, n); `n` must be positive.
    pub fn below(&mut self, n: u64) -> u64 {
        // Rejection keeps the draw exactly uniform.
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let x = self.next_u64();
            if x < zone {
                return x % n;
            }
        }
    }

    /// Uniform in [lo, hi].
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
    }

    /// A uniformly chosen element.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// A pronounceable invented name, so no item names a real entity.
pub fn name(g: &mut Seeded) -> String {
    const ONSETS: [&str; 16] = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "th", "br"];
    const VOWELS: [&str; 6] = ["a", "e", "i", "o", "u", "ai"];
    let syllables = 2 + g.below(2);
    let mut word: String = (0..syllables).map(|_| format!("{}{}", g.pick(&ONSETS), g.pick(&VOWELS))).collect();
    if g.chance(0.5) {
        word.push_str(g.pick(&["n", "r", "l", "s"]));
    }
    let mut chars = word.chars();
    chars.next().map(|c| c.to_ascii_uppercase().to_string() + chars.as_str()).unwrap_or_default()
}

/// Which wordings an item may use: the first half of a kind's templates
/// train, the rest are held out for the exam's paraphrase split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Templates {
    Train,
    HeldOut,
}

impl Templates {
    pub(super) fn draw(self, g: &mut Seeded, count: usize) -> usize {
        let half = count / 2;
        match self {
            Templates::Train => g.below(half as u64) as usize,
            Templates::HeldOut => half + g.below((count - half) as u64) as usize,
        }
    }
}
