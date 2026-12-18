// SPDX-License-Identifier: Apache-2.0
//! The `chat` command: arguments, loading the checkpoint and its tokenizer,
//! and the loop of turns.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::Args;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::training::load_checkpoint;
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

/// The conversation of the lines of `input`, one reply per line to `output`.
pub fn converse(a: &ChatArgs, input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let sampling = Sampling { temperature: a.temperature, top_p: a.top_p, seed: a.seed };
    sampling.validate().map_err(invalid)?;
    let limits = Limits { max_new: a.max_new, max_seconds: a.max_seconds };
    if limits.max_new == 0 || limits.max_seconds.is_nan() || limits.max_seconds <= 0.0 {
        return Err(invalid("max_new and max_seconds must be positive"));
    }
    let bytes = fs::read(&a.checkpoint)?;
    let ck = load_checkpoint(&bytes)?;
    let identity = ck.config.tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let engine = InferEngine::for_prompts(&ck.layout, &ck.state.params, a.device, 1).map_err(io::Error::other)?;
    let mut recorder = match &a.record {
        Some(path) => Some(Recorder::create(path, &json!({
            "format": "noetaryn.chat-record",
            "format_version": 1,
            "checkpoint_sha256": Digest::of(&bytes).to_hex(),
            "step": ck.state.step,
            "tokenizer": identity.to_hex(),
            "sampling": sampling,
            "limits": limits,
        }))?),
        None => None,
    };
    let mut session = Session::new(engine, &bpe, Sampler::new(sampling), limits, ck.layout.config.ctx);
    for line in input.lines() {
        let line = line?;
        let text = line.trim_end();
        if text.is_empty() {
            continue;
        }
        let reply = session.turn(text)?;
        writeln!(output, "{}", reply.text)?;
        output.flush()?;
        if let Some(r) = recorder.as_mut() {
            r.line(&json!({"role": "user", "text": text}))?;
            r.line(&json!({"role": "assistant", "text": reply.text, "tokens": reply.tokens, "stop": reply.stop, "seconds": reply.seconds}))?;
        }
    }
    Ok(())
}
