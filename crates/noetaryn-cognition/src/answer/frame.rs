// SPDX-License-Identifier: Apache-2.0
//! The user's turn as the model reads it. `noetaryn chat` and the
//! evaluator's acceptance tests frame turns with this one function, so the
//! pipeline that is qualified is the pipeline that runs
//! (docs/evaluation/ACCEPTANCE.md).

use std::fmt::Write;

use super::{arithmetic, render, Exchange, Statement};

/// Longest excerpt of an earlier turn framed into a new one, in bytes.
pub const EXCERPT_BYTES: usize = 320;
/// Statements framed into a turn: room for every attribute of the person a
/// question names when its words match only the name.
pub const MEMORY_TOP: usize = 8;

/// At most `EXCERPT_BYTES` of `text`, cut at a character boundary.
pub fn excerpt(text: &str) -> &str {
    let mut end = text.len().min(EXCERPT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// The turn framed for the model: the retrieved statements with
/// their reviews, the earlier exchange it recalls and the exact value of
/// its arithmetic, then the question.
pub fn frame(question: &str, retrieved: &[&Statement], recalled: Option<&Exchange>) -> String {
    let exact = arithmetic(question).and_then(|a| a.value.ok());
    if retrieved.is_empty() && recalled.is_none() && exact.is_none() {
        return question.to_owned();
    }
    let mut text = String::from("Memory:\n");
    for s in retrieved {
        let _ = writeln!(text, "{} (review={})", s.text(), s.status.as_str());
    }
    if let Some(e) = recalled {
        let _ = writeln!(text, "Earlier conversation:\nUser: {}\nAssistant: {}", excerpt(&e.user), excerpt(&e.assistant));
    }
    if let Some(v) = exact {
        let _ = writeln!(text, "Exact value: {}", render(&v));
    }
    text.push_str("Question:\n");
    text.push_str(question);
    text
}
