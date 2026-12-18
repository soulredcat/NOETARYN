// SPDX-License-Identifier: Apache-2.0
//! Explicit scoring windows for full documents and assistant-answer targets.

use std::io;

use crate::corpus::tokens::assistant_windows;
use super::scoring::{LanguageMetrics, Scorer, TokenDocs};

/// One window of a document's sliding-window scoring: the model reads
/// `doc[start..end - 1]` and the predictions of `doc[start + score_from..end]`
/// are scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start: usize,
    pub end: usize,
    pub score_from: usize,
}

/// Windows of the model context `ctx` over a document of `len` tokens, with
/// half-context stride: each token after the first is scored once, with at
/// least half a context of history.
pub fn sliding_windows(ctx: usize, len: usize) -> Vec<Window> {
    let (span, stride) = (ctx + 1, (ctx / 2).max(1));
    let (mut windows, mut scored_to, mut start) = (Vec::new(), 1, 0);
    while scored_to < len {
        let end = (start + span).min(len);
        windows.push(Window { start, end, score_from: scored_to - start });
        scored_to = end;
        start += stride;
    }
    windows
}


pub trait WindowScorer: Scorer {
    /// Scores only the declared targets, with the context in each window.
    fn window_bits(&mut self, docs: &[Vec<u32>], windows: &[Vec<Window>], threads: usize) -> io::Result<Vec<(f64, usize)>>;
    /// Greedy continuation until the requested stop token (excluded from the result).
    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, threads: usize) -> io::Result<Vec<Vec<u32>>>;
}

pub(crate) fn document_windows(ctx: usize, docs: &[Vec<u32>]) -> Vec<Vec<Window>> {
    docs.iter().map(|doc| sliding_windows(ctx, doc.len())).collect()
}

pub(crate) fn validate_windows(ctx: usize, docs: &[Vec<u32>], windows: &[Vec<Window>]) -> io::Result<()> {
    if docs.len() != windows.len() || docs.iter().zip(windows).any(|(doc, ws)| ws.iter().any(|w| {
        w.start >= w.end || w.end > doc.len() || w.end - w.start > ctx + 1 || w.score_from == 0 || w.score_from >= w.end - w.start
    })) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid scoring windows"));
    }
    Ok(())
}

/// Bits per assistant text byte, including the probability of ending each
/// assistant turn. The document bytes are counted by the tokenizer at intake.
pub fn dialogue_tokens(scorer: &mut impl WindowScorer, ctx: usize, set: &TokenDocs, threads: usize) -> io::Result<LanguageMetrics> {
    let windows = set.docs.iter().map(|doc| assistant_windows(doc, ctx)).collect::<io::Result<Vec<_>>>()?;
    let bits: f64 = scorer.window_bits(&set.docs, &windows, threads)?.iter().map(|r| r.0).sum();
    Ok(LanguageMetrics { documents: set.docs.len(), bytes: set.bytes, bits_per_byte: bits / set.bytes.max(1) as f64 })
}
