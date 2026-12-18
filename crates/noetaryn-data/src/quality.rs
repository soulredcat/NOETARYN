// SPDX-License-Identifier: Apache-2.0
//! Quality gates on English text. Keep role boundaries in the content identity.

use noetaryn_store::Digest;
use serde::Serialize;

use crate::dedup::Signature;

const ARTICLE_WORDS: usize = 32;
const DIALOGUE_WORDS: usize = 6;
const LETTER_PERCENT: usize = 50;
const ASCII_PERCENT: usize = 85;
const ENGLISH: &[&str] = &[
    "a", "an", "and", "as", "are", "at", "be", "by", "can", "did", "do", "does", "for", "from", "has", "have",
    "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
];

pub(crate) fn policy() -> String {
    format!("en-v1; article >= {ARTICLE_WORDS} words; dialogue >= {DIALOGUE_WORDS}; letters >= {LETTER_PERCENT}% of nonspace; ASCII >= {ASCII_PERCENT}% of letters; English markers >= 1 per 25 words; reject control characters and boilerplate")
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum Body {
    Article { text: String },
    Dialogue { turns: Vec<Turn> },
}

#[derive(Serialize)]
pub(crate) struct Turn {
    pub role: &'static str,
    pub text: String,
}

pub(crate) struct Item {
    pub key: String,
    pub outcome: std::result::Result<(Body, Signature), &'static str>,
}

impl Item {
    pub fn reject(key: String, why: &'static str) -> Self {
        Self { key, outcome: Err(why) }
    }

    pub fn prepare(key: String, body: Body) -> Self {
        let joined;
        let (text, dialogue) = match &body {
            Body::Article { text } => (text.as_str(), false),
            Body::Dialogue { turns } => {
                joined = turns.iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join("\n");
                (joined.as_str(), true)
            }
        };
        if let Some(reason) = reject(text, dialogue) {
            return Self::reject(key, reason);
        }
        let bytes = serde_json::to_vec(&body).expect("body contains only strings and lists");
        let sig = Signature::new(Digest::of(&bytes), text, dialogue);
        Self {
            key,
            outcome: Ok((body, sig)),
        }
    }
}

fn reject(text: &str, dialogue: bool) -> Option<&'static str> {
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
    let mut words = 0;
    let mut markers = 0;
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
    if [
        "#redirect",
        "may refer to:",
        "enable javascript",
        "accept all cookies",
        "as an ai language model",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
    {
        return Some("boilerplate");
    }
    None
}
