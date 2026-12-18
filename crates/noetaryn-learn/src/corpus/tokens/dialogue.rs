// SPDX-License-Identifier: Apache-2.0
//! Assistant-answer ranges in the tokenizer v2 conversation format.

use std::io;
use std::ops::Range;

use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};

use crate::evaluation::scoring::Window;

/// The text and end-of-turn targets of every assistant turn. Role markers,
/// user turns, document boundaries and padding never become loss targets.
pub fn assistant_ranges(doc: &[u32]) -> io::Result<Vec<Range<usize>>> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "malformed tokenizer v2 dialogue");
    if doc.first() != Some(&BOS) {
        return Err(bad());
    }
    let mut ranges = Vec::new();
    let mut at = 1;
    let mut expected = USER;
    while at < doc.len() {
        if doc[at] != expected {
            return Err(bad());
        }
        let from = at + 1;
        at = from;
        while at < doc.len() && doc[at] != END_OF_TURN {
            if [BOS, USER, ASSISTANT].contains(&doc[at]) {
                return Err(bad());
            }
            at += 1;
        }
        if at == doc.len() || at == from {
            return Err(bad());
        }
        at += 1;
        if expected == ASSISTANT {
            ranges.push(from..at);
        }
        expected = if expected == USER { ASSISTANT } else { USER };
    }
    Ok(ranges)
}

/// Deterministic windows covering each assistant target once. Long answers
/// are divided into blocks of at most half a context, with as much preceding
/// conversation as fits in each window. Every window stays inside its document.
pub fn assistant_windows(doc: &[u32], ctx: usize) -> io::Result<Vec<Window>> {
    if ctx == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "context must be positive"));
    }
    let stride = (ctx / 2).max(1);
    let mut windows = Vec::new();
    for range in assistant_ranges(doc)? {
        for from in (range.start..range.end).step_by(stride) {
            let end = (from + stride).min(range.end);
            let start = end.saturating_sub(ctx + 1);
            windows.push(Window { start, end, score_from: from - start });
        }
    }
    Ok(windows)
}
