// SPDX-License-Identifier: Apache-2.0
//! `en-v1`, the admission policy the engine replaced (M5), frozen as a
//! baseline of the A1 exam: character, length and English-marker rules and
//! boilerplate phrases. Its arm then refuses exact and near duplicates.

use noetaryn_text::{Body, Signature};

const ARTICLE_WORDS: usize = 32;
const DIALOGUE_WORDS: usize = 6;
const LETTER_PERCENT: usize = 50;
const ASCII_PERCENT: usize = 85;
const ENGLISH: &[&str] = &[
    "a", "an", "and", "as", "are", "at", "be", "by", "can", "did", "do", "does", "for", "from", "has", "have",
    "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
];
const BOILERPLATE: [&str; 5] = ["#redirect", "may refer to:", "enable javascript", "accept all cookies", "as an ai language model"];

/// The body's near-duplicate signature, or the rule it fails.
pub(super) fn signature(body: &Body) -> Result<Signature, &'static str> {
    let (text, dialogue) = (body.text(), body.is_dialogue());
    match reject(&text, dialogue) {
        Some(reason) => Err(reason),
        None => Ok(Signature::new(body.digest(), &text, dialogue)),
    }
}

pub(super) fn reject(text: &str, dialogue: bool) -> Option<&'static str> {
    let (mut letters, mut visible, mut ascii) = (0, 0, 0);
    for c in text.chars() {
        if c.is_control() && !matches!(c, '\t' | '\r' | '\n') {
            return Some("control");
        }
        visible += usize::from(!c.is_whitespace());
        letters += usize::from(c.is_alphabetic());
        ascii += usize::from(c.is_ascii_alphabetic());
    }
    if 100 * letters < visible * LETTER_PERCENT || 100 * ascii < letters * ASCII_PERCENT {
        return Some("characters");
    }
    let lower = text.to_ascii_lowercase();
    let (mut words, mut markers) = (0, 0);
    for word in lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
        words += 1;
        markers += usize::from(ENGLISH.contains(&word));
    }
    if words < if dialogue { DIALOGUE_WORDS } else { ARTICLE_WORDS } {
        return Some("short");
    }
    if markers * 25 < words {
        return Some("language");
    }
    if BOILERPLATE.iter().any(|phrase| lower.contains(phrase)) {
        return Some("boilerplate");
    }
    None
}
