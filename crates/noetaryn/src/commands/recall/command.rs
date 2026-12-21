// SPDX-License-Identifier: Apache-2.0
//! Read a single private question and return a local answer with retrieval provenance.

use std::fs;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_cognition::conversation::{Limits, Sampling};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::{Digest, LocalCas};
use serde_json::json;

use crate::decoder::{Decoder, Sampler};

use super::args::RecallArgs;
use super::prepare::{invalid, RecallContext};

pub fn run(args: &RecallArgs) -> io::Result<()> {
    run_io(args, &ConnectionSpec::from_env().map_err(io::Error::other)?, io::stdin().lock(), io::stdout().lock())
}

fn read_question(input: impl Read, max_bytes: usize) -> io::Result<String> {
    let bound = max_bytes.checked_add(1).ok_or_else(|| invalid("question byte limit overflows"))?;
    let mut bytes = Vec::new();
    input.take(bound as u64).read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes { return Err(invalid("question exceeds its input byte limit")); }
    let text = String::from_utf8(bytes).map_err(|_| invalid("question is not UTF-8"))?;
    let question = text.trim_end_matches(['\r', '\n']);
    if question.trim().is_empty() { return Err(invalid("supply a question on standard input")); }
    Ok(question.to_owned())
}

pub(super) fn run_io(args: &RecallArgs, connection: &ConnectionSpec, input: impl Read, mut output: impl Write) -> io::Result<()> {
    let started = Instant::now();
    let sampling = Sampling { temperature: args.temperature, top_p: args.top_p, seed: args.seed };
    sampling.validate().map_err(invalid)?;
    let limits = Limits { max_new: args.max_new, max_seconds: args.max_seconds };
    limits.validate().map_err(invalid)?;
    if args.max_memory_bytes == 0 { return Err(invalid("memory byte ceiling must be positive")); }
    let bytes = fs::read(&args.checkpoint)?;
    let checkpoint = load_frozen_checkpoint(&bytes)?;
    let identity = Digest::of(&bytes);
    drop(bytes);
    let tokenizer = checkpoint.config.tokenizer.ok_or_else(|| invalid("recall requires a tokenizer-v2 checkpoint"))?;
    let cas = Arc::new(LocalCas::open(&args.cas, Default::default()).map_err(io::Error::other)?);
    let bpe = tokenizer_of(&cas, &tokenizer)?;
    let model = &checkpoint.layout.config;
    let capacity = args.context_tokens.unwrap_or(model.ctx);
    if !model.steps.is_shared() || model.vocab != bpe.vocab_size() as usize || bpe.digest() != tokenizer
        || capacity > model.ctx || capacity < 5 || args.max_new > capacity - 5 {
        return Err(invalid("checkpoint role interface, tokenizer or context/reply budget is invalid"));
    }
    let max_bytes = capacity.checked_mul(bpe.max_token_bytes()).ok_or_else(|| invalid("question byte limit overflows"))?;
    let question = read_question(input, max_bytes)?;
    if WorkingContext::bounded_fresh_query(&bpe, capacity, args.max_new, &question)?.is_none() {
        return Err(invalid("question and reserved reply exceed the selected context"));
    }
    let context = RecallContext { bpe: &bpe, capacity, max_new: args.max_new, max_memory_bytes: args.max_memory_bytes, question: &question };
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let mut catalog = runtime.block_on(Catalog::open_read_only(connection)).map_err(io::Error::other)?;
    let prepared = runtime.block_on(context.prepare(&mut catalog, cas, &args.source))?;
    let engine = InferEngine::for_prompts(&checkpoint.layout, &checkpoint.params, args.device, 1).map_err(io::Error::other)?;
    let step = checkpoint.step;
    drop(checkpoint);
    runtime.block_on(prepared.recheck(&mut catalog))?;
    let room = capacity - prepared.prompt.len() - 1;
    let mut decoder = Decoder::new(engine, &bpe, Sampler::new(sampling), limits);
    let reply = decoder.generate(&prepared.prompt, 0, room, Instant::now())?.reply;
    // Suppress the answer if a reviewed record lost access while generating.
    runtime.block_on(prepared.recheck(&mut catalog))?;
    let report = json!({"format": "noetaryn.memory-recall", "format_version": 1,
        "checkpoint_sha256": identity, "checkpoint_step": step, "tokenizer": tokenizer, "context_tokens": capacity,
        "max_memory_bytes": args.max_memory_bytes, "limits": limits, "sampling": sampling,
        "prompt_tokens": prepared.prompt.len(), "prompt_token_sha256": Digest::of(&serde_json::to_vec(&prepared.prompt).map_err(io::Error::other)?),
        "retrieval": prepared.trace, "included_memory": prepared.memory, "memory_context": prepared.context,
        "retrieval_seconds": prepared.retrieval_seconds, "answer": reply, "seconds": started.elapsed().as_secs_f64()});
    serde_json::to_writer_pretty(&mut output, &report).map_err(io::Error::other)?;
    writeln!(output)?;
    output.flush()
}
