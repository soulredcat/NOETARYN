// SPDX-License-Identifier: Apache-2.0
//! Words and sentences. A word is a maximal run of alphanumeric characters,
//! lowercased; a number is a word of ASCII digits only. A sentence ends at a
//! line break, or at `.`, `!` or `?` followed by white space or the end of
//! the text; only the latter is terminated.

/// The identity of a lowercased word: 64-bit FNV-1a of its UTF-8 bytes.
pub(crate) fn word_hash(word: &str) -> u64 {
    word.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// The SplitMix64 finalizer, which spreads identities over table buckets.
pub(crate) fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Word {
    pub hash: u64,
    pub number: bool,
}

/// The words of `text`, in order.
pub(crate) fn words(text: &str) -> Vec<Word> {
    let (mut out, mut word, mut digits) = (Vec::new(), String::new(), true);
    for c in text.chars().chain(std::iter::once(' ')) {
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
            digits &= c.is_ascii_digit();
        } else if !word.is_empty() {
            out.push(Word { hash: word_hash(&word), number: digits });
            word.clear();
            digits = true;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sentence<'a> {
    pub text: &'a str,
    pub terminated: bool,
}

/// The sentences of `text`, trimmed, without empty ones.
pub(crate) fn sentences(text: &str) -> Vec<Sentence<'_>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let end = match c {
            '\n' => Some((i, i + 1, false)),
            '.' | '!' | '?' => match chars.peek() {
                Some(&(_, next)) if !next.is_whitespace() => None,
                _ => Some((i + 1, i + 1, true)),
            },
            _ => None,
        };
        if let Some((stop, next, terminated)) = end {
            push(&mut out, &text[start..stop], terminated);
            start = next;
        }
    }
    push(&mut out, &text[start..], false);
    out
}

fn push<'a>(out: &mut Vec<Sentence<'a>>, text: &'a str, terminated: bool) {
    let text = text.trim();
    if !text.is_empty() {
        out.push(Sentence { text, terminated });
    }
}
