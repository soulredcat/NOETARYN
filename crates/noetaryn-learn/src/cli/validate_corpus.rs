// SPDX-License-Identifier: Apache-2.0
//! Frozen-checkpoint scoring of the admitted, pinned internal validation split,
//! or of another token manifest's split of the same tokenizer: the baseline of
//! a run that continues the checkpoint on that manifest.

use std::fs;
use std::io;
use std::path::Path;
use std::time::Instant;

use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens;
use noetaryn_learn::evaluation::scoring::language_tokens;
use noetaryn_learn::evaluation::windows::dialogue_tokens;
use noetaryn_learn::training::{load_frozen_checkpoint, peak_rss_bytes, CorpusInput};
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

pub(super) fn run(checkpoint: &Path, cas: &Path, other: Option<CorpusInput>, assistant_only: bool, threads: usize, device: usize) -> io::Result<Value> {
    let started = Instant::now();
    let bytes = fs::read(checkpoint)?;
    let digest = Digest::of(&bytes);
    let frozen = load_frozen_checkpoint(&bytes)?;
    drop(bytes);
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
    let pinned = other.is_none();
    let input = other.or_else(|| frozen.config.corpus.clone()).ok_or_else(|| invalid("checkpoint has no pinned token corpus"))?;
    super::train::require_corpus_admission(&input.token_manifest)?;
    let store = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let load = if assistant_only { tokens::load_dialogue } else { tokens::load };
    let corpus = load(&store, &input.token_manifest, &input.selection, input.valid_per_million, frozen.config.seed, threads)?;
    if Some(corpus.tokenizer.digest()) != frozen.config.tokenizer || corpus.tokenizer.vocab_size() as usize != frozen.layout.config.vocab {
        return Err(invalid("checkpoint and corpus tokenizers differ"));
    }
    if corpus.valid.docs.is_empty() || corpus.valid.bytes == 0 {
        return Err(invalid("internal validation split has no text"));
    }
    let valid = corpus.valid;
    drop(corpus.train);
    // Use a single scoring sequence, matching the registered B1 training
    // validation workspace, and retain only the frozen checkpoint parameters.
    let mut scorer = InferEngine::for_prompts(&frozen.layout, &frozen.params, device, 1)?;
    let metrics = if assistant_only {
        dialogue_tokens(&mut scorer, frozen.layout.config.ctx, &valid, threads)?
    } else {
        language_tokens(&mut scorer, &valid, threads)?
    };
    if !metrics.bits_per_byte.is_finite() || metrics.bits_per_byte < 0.0 {
        return Err(invalid("nonfinite internal validation metric"));
    }
    Ok(json!({"format": "noetaryn.internal-corpus-validation", "format_version": 1,
        "checkpoint_sha256": digest, "step": frozen.step, "parameters": frozen.layout.total,
        "tokenizer": frozen.config.tokenizer, "corpus": input, "pinned": pinned, "assistant_only": assistant_only,
        "scoring": "cuda_fp32", "validation_sequences": 1, "metrics": metrics,
        "seconds": started.elapsed().as_secs_f64(), "peak_rss_bytes": peak_rss_bytes()}))
}
