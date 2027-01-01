// SPDX-License-Identifier: Apache-2.0
//! Frozen-checkpoint scoring of either family on the admitted, pinned internal
//! validation split, or on another token manifest's split of the same
//! tokenizer: the baseline of a run that continues the checkpoint on that
//! manifest, or a held-out manifest scored whole (`--valid-per-million
//! 1000000`).

use std::fs;
use std::io;
use std::path::Path;
use std::time::Instant;

use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens;
use noetaryn_learn::evaluation::candidate::{Candidate, BACKBONE_DEVICE_SEQUENCES};
use noetaryn_learn::evaluation::scoring::{language_tokens, LanguageMetrics, TokenDocs};
use noetaryn_learn::evaluation::windows::{dialogue_tokens, WindowScorer};
use noetaryn_learn::training::{peak_rss_bytes, CorpusInput};
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

/// Bits per byte of `valid`, or of its assistant answers only.
fn measure(scorer: &mut impl WindowScorer, assistant_only: bool, ctx: usize, valid: &TokenDocs, threads: usize) -> io::Result<LanguageMetrics> {
    if assistant_only {
        dialogue_tokens(scorer, ctx, valid, threads)
    } else {
        language_tokens(scorer, valid, threads)
    }
}

/// Scores a checkpoint of either family: a Transformer with one scoring
/// sequence, matching the registered B1 training validation workspace; the
/// backbone under its exit rule with the evaluator's fixed batch.
pub(super) fn run(checkpoint: &Path, cas: &Path, other: Option<CorpusInput>, assistant_only: bool, threads: usize, device: usize) -> io::Result<Value> {
    let started = Instant::now();
    let bytes = fs::read(checkpoint)?;
    let digest = Digest::of(&bytes);
    let candidate = Candidate::load(&bytes)?;
    drop(bytes);
    let (family, seed, tokenizer, vocab, ctx, corpus, step, parameters) = match &candidate {
        Candidate::Transformer(c) => ("transformer", c.config.seed, c.config.tokenizer, c.layout.config.vocab, c.layout.config.ctx, c.config.corpus.clone(), c.step, c.layout.total),
        Candidate::Backbone(b) => ("backbone", b.config.seed, b.config.tokenizer, b.config.backbone.vocab, b.config.backbone.ctx, b.config.corpus.clone(), b.state.step, b.layout.parameters()),
    };
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
    let pinned = other.is_none();
    let input = other.or(corpus).ok_or_else(|| invalid("checkpoint has no pinned token corpus"))?;
    super::train::require_corpus_admission(&input.token_manifest)?;
    let store = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let load = if assistant_only { tokens::load_dialogue } else { tokens::load };
    let corpus = load(&store, &input.token_manifest, &input.selection, input.valid_per_million, seed, threads)?;
    if Some(corpus.tokenizer.digest()) != tokenizer || corpus.tokenizer.vocab_size() as usize != vocab {
        return Err(invalid("checkpoint and corpus tokenizers differ"));
    }
    if corpus.valid.docs.is_empty() || corpus.valid.bytes == 0 {
        return Err(invalid("internal validation split has no text"));
    }
    let valid = corpus.valid;
    drop(corpus.train);
    let (metrics, sequences) = match &candidate {
        Candidate::Transformer(c) => (measure(&mut InferEngine::for_prompts(&c.layout, &c.params, device, 1)?, assistant_only, ctx, &valid, threads)?, 1),
        Candidate::Backbone(b) => {
            let mut scorer = BackboneInference::new(device, &b.layout, &b.state.params, BACKBONE_DEVICE_SEQUENCES)?;
            (measure(&mut scorer, assistant_only, ctx, &valid, threads)?, BACKBONE_DEVICE_SEQUENCES)
        }
    };
    if !metrics.bits_per_byte.is_finite() || metrics.bits_per_byte < 0.0 {
        return Err(invalid("nonfinite internal validation metric"));
    }
    Ok(json!({"format": "noetaryn.internal-corpus-validation", "format_version": 1,
        "checkpoint_sha256": digest, "family": family, "step": step, "parameters": parameters,
        "tokenizer": tokenizer, "corpus": input, "pinned": pinned, "assistant_only": assistant_only,
        "scoring": "cuda_fp32", "validation_sequences": sequences, "metrics": metrics,
        "seconds": started.elapsed().as_secs_f64(), "peak_rss_bytes": peak_rss_bytes()}))
}
