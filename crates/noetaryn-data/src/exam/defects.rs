// SPDX-License-Identifier: Apache-2.0
//! The registered defect classes of A1, each a deterministic function of its
//! source text and a seeded generator. Line breaks are kept wherever a class
//! keeps sentences, so a dialogue keeps its turns.

use noetaryn_admission::sentences;

/// SplitMix64.
pub(super) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

/// D1: the words of every sentence in a seeded order.
pub(super) fn salad(text: &str, rng: &mut Rng) -> String {
    let lines = text.lines().map(|line| {
        let shuffled = sentences(line).into_iter().map(|s| {
            let mut words: Vec<&str> = s.text.split_whitespace().collect();
            rng.shuffle(&mut words);
            words.join(" ")
        });
        shuffled.collect::<Vec<_>>().join(" ")
    });
    lines.collect::<Vec<_>>().join("\n")
}

/// D2: the first 40 words repeated up to the source's word count.
pub(super) fn repetition(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let head = &words[..words.len().min(40)];
    head.iter().cycle().take(words.len()).copied().collect::<Vec<_>>().join(" ")
}

/// D3: the words, without punctuation, in lines of one to three words.
pub(super) fn fragments(text: &str, rng: &mut Rng) -> String {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>())
        .filter(|w| !w.is_empty())
        .collect();
    let mut lines = Vec::new();
    let mut rest = &words[..];
    while !rest.is_empty() {
        let (line, tail) = rest.split_at((1 + rng.below(3)).min(rest.len()));
        lines.push(line.join(" "));
        rest = tail;
    }
    lines.join("\n")
}

/// D4: one letter in five, on average, replaced by a lowercase ASCII letter.
pub(super) fn noise(text: &str, rng: &mut Rng) -> String {
    text.chars()
        .map(|c| if c.is_alphabetic() && rng.below(5) == 0 { char::from(b'a' + rng.below(26) as u8) } else { c })
        .collect()
}

/// D5: the sentences that hold a digit, every digit moved by a nonzero offset.
pub(super) fn conflict(text: &str, rng: &mut Rng) -> String {
    let changed = sentences(text).into_iter().filter(|s| s.text.bytes().any(|b| b.is_ascii_digit())).map(|s| {
        s.text
            .chars()
            .map(|c| match c.to_digit(10) {
                Some(d) if c.is_ascii_digit() => char::from_digit((d + 1 + rng.below(9) as u32) % 10, 10).expect("a digit"),
                _ => c,
            })
            .collect::<String>()
    });
    changed.collect::<Vec<_>>().join(" ")
}

/// D6: the sentences in a seeded order, 30% of them removed.
pub(super) fn abridged(text: &str, rng: &mut Rng) -> String {
    let mut kept: Vec<&str> = sentences(text).into_iter().map(|s| s.text).collect();
    rng.shuffle(&mut kept);
    kept.truncate(kept.len() - kept.len() * 3 / 10);
    kept.join(" ")
}
