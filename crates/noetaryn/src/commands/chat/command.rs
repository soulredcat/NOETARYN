// SPDX-License-Identifier: Apache-2.0
//! The `chat` command: arguments, loading the checkpoint and its tokenizer,
//! and the loop of turns.

use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

use clap::Args;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::{Digest, LocalCas};
use serde_json::json;

use super::*;

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// Checkpoint trained with tokenizer v2; read, never written.
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// Object store that holds the checkpoint's tokenizer.
    #[arg(long)]
    pub cas: PathBuf,
    /// Sampling temperature; 0 chooses the most likely token.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// Share of the probability the drawn token comes from.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Most tokens of one reply.
    #[arg(long, default_value_t = 256)]
    pub max_new: usize,
    /// Longest time of one reply, in seconds.
    #[arg(long, default_value_t = 60.0)]
    pub max_seconds: f64,
    /// Record the conversation in this new file (keep it in the private workspace).
    #[arg(long)]
    pub record: Option<PathBuf>,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub device: usize,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

pub fn run(a: &ChatArgs) -> io::Result<()> {
    converse(a, io::stdin().lock(), io::stdout().lock())
}

/// Reads one line without allocating beyond the largest representable turn.
pub(super) fn read_turn(input: &mut impl BufRead, max_bytes: usize) -> io::Result<Option<String>> {
    let bound = max_bytes.checked_add(2).ok_or_else(|| invalid("input byte limit overflows"))?;
    let mut bytes = Vec::new();
    if input.take(bound as u64).read_until(b'\n', &mut bytes)? == 0 {
        return Ok(None);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    if bytes.len() > max_bytes {
        return Err(invalid("user turn exceeds the model's input byte limit"));
    }
    String::from_utf8(bytes).map(Some).map_err(|_| invalid("user turn is not UTF-8"))
}

/// The conversation of the lines of `input`, one reply per line to `output`.
pub fn converse(a: &ChatArgs, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let sampling = Sampling { temperature: a.temperature, top_p: a.top_p, seed: a.seed };
    sampling.validate().map_err(invalid)?;
    let limits = Limits { max_new: a.max_new, max_seconds: a.max_seconds };
    if limits.max_new == 0 || !limits.max_seconds.is_finite() || limits.max_seconds <= 0.0 {
        return Err(invalid("max_new must be positive and max_seconds finite and positive"));
    }
    let bytes = fs::read(&a.checkpoint)?;
    let ck = load_frozen_checkpoint(&bytes)?;
    let checkpoint_sha256 = a.record.as_ref().map(|_| Digest::of(&bytes).to_hex());
    drop(bytes);
    let identity = ck.config.tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let ctx = ck.layout.config.ctx;
    let step = ck.step;
    let max_bytes = ctx.checked_mul(bpe.max_token_bytes()).ok_or_else(|| invalid("input byte limit overflows"))?;
    let engine = InferEngine::for_prompts(&ck.layout, &ck.params, a.device, 1).map_err(io::Error::other)?;
    drop(ck);
    let mut recorder = match &a.record {
        Some(path) => Some(Recorder::create(path, &json!({
            "format": "noetaryn.chat-record",
            "format_version": 1,
            "created_unix_ms": unix_ms()?,
            "checkpoint_sha256": checkpoint_sha256,
            "step": step,
            "tokenizer": identity.to_hex(),
            "sampling": sampling,
            "limits": limits,
        }))?),
        None => None,
    };
    let mut session = Session::new(engine, &bpe, Sampler::new(sampling), limits, ctx);
    while let Some(line) = read_turn(&mut input, max_bytes)? {
        let text = line.trim_end();
        if text.is_empty() {
            continue;
        }
        let received_unix_ms = recorder.as_ref().map(|_| unix_ms()).transpose()?;
        let reply = session.turn(text)?;
        writeln!(output, "{}", reply.text)?;
        output.flush()?;
        if let Some(r) = recorder.as_mut() {
            r.line(&json!({"role": "user", "text": text, "recorded_unix_ms": received_unix_ms}))?;
            r.line(&json!({"role": "assistant", "text": reply.text, "recorded_unix_ms": unix_ms()?,
                "tokens": reply.tokens, "stop": reply.stop, "seconds": reply.seconds}))?;
        }
    }
    Ok(())
}
