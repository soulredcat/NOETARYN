// SPDX-License-Identifier: Apache-2.0
//! Read-only accounting of the actual assistant-target windows before a
//! dialogue-tuning experiment is registered.

use std::io;
use std::path::Path;
use std::time::Instant;

use noetaryn_learn::corpus::tokens::{assistant_windows, load_dialogue};
use noetaryn_learn::evaluation::scoring::Window;
use noetaryn_learn::training::PackedDialogue;
use noetaryn_store::formats::tree::Selection;
use noetaryn_store::{Digest, LocalCas};
use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub(super) struct WindowTotals {
    windows: u64,
    positions: u64,
    supervised_positions: u64,
    context_only_positions: u64,
    padding_positions: u64,
    largest_supervised_window: u64,
}

pub(super) fn totals(ctx: usize, windows: &[Window]) -> io::Result<WindowTotals> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "invalid assistant window or position budget");
    let span = ctx.checked_add(1).ok_or_else(bad)?;
    let mut totals = WindowTotals { windows: windows.len() as u64,
        positions: (windows.len() as u64).checked_mul(ctx as u64).ok_or_else(bad)?, ..WindowTotals::default() };
    for w in windows {
        let len = w.end.checked_sub(w.start).ok_or_else(bad)?;
        if len > span || w.score_from == 0 || w.score_from >= len {
            return Err(bad());
        }
        let supervised = (len - w.score_from) as u64;
        totals.supervised_positions += supervised;
        totals.context_only_positions += (w.score_from - 1) as u64;
        totals.padding_positions += (span - len) as u64;
        totals.largest_supervised_window = totals.largest_supervised_window.max(supervised);
    }
    Ok(totals)
}

pub(super) fn run(manifest: Digest, selection: &Selection, cas: &Path, ctx: usize, valid_per_million: u32, threads: usize) -> io::Result<Value> {
    if ctx == 0 || ctx == usize::MAX || !(1..1_000_000).contains(&valid_per_million) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "dialogue accounting needs a positive context and a nonempty validation split"));
    }
    let started = Instant::now();
    super::train::require_corpus_admission(&manifest)?;
    let cas = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    // Document order affects the offsets, never these aggregate counts.
    let corpus = load_dialogue(&cas, &manifest, selection, valid_per_million, 0, threads)?;
    let training = corpus.train.dialogue_windows(ctx)?;
    let validation = corpus.valid.docs.iter().map(|doc| assistant_windows(doc, ctx))
        .collect::<io::Result<Vec<_>>>()?.into_iter().flatten().collect::<Vec<_>>();
    Ok(json!({"format": "noetaryn.dialogue-window-accounting", "format_version": 1,
        "token_manifest": manifest, "branches": corpus.branches, "tokenizer": corpus.tokenizer.digest(), "context": ctx,
        "valid_per_million": valid_per_million, "training_documents": corpus.train_documents,
        "training_stream_tokens": corpus.train.len(), "training_windows": totals(ctx, &training)?,
        "training_packed_windows": PackedDialogue::new(training, ctx)?.totals()?,
        "validation_documents": corpus.valid.docs.len(), "validation_assistant_bytes": corpus.valid.bytes,
        "validation_windows": totals(ctx, &validation)?, "validation_packed_windows": PackedDialogue::new(validation, ctx)?.totals()?, "seconds": started.elapsed().as_secs_f64()}))
}
