// SPDX-License-Identifier: Apache-2.0
//! One conversation: turns encoded with role tokens, each extending the
//! sequence in the engine's cache, and replies bounded by explicit limits.

use std::io;
use std::time::Instant;

use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_tokenizer::bpe::{Bpe, Encoder, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};
use serde::Serialize;

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Limits {
    /// Most tokens of one reply.
    pub max_new: usize,
    /// Longest time of one reply, in seconds.
    pub max_seconds: f64,
}

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    /// The model ended its turn.
    EndOfTurn,
    /// The model wrote another special token (a document or role boundary).
    Special,
    NewTokens,
    Time,
    Context,
}

#[derive(Debug)]
pub struct Reply {
    pub text: String,
    pub tokens: usize,
    pub stop: Stop,
    pub seconds: f64,
}

pub struct Session<'b> {
    engine: InferEngine,
    bpe: &'b Bpe,
    encoder: Encoder<'b>,
    sampler: Sampler,
    limits: Limits,
    ctx: usize,
    /// The conversation so far, from BOS; the first `cached` tokens are in
    /// the engine's cache.
    tokens: Vec<u32>,
    cached: usize,
}

impl<'b> Session<'b> {
    pub fn new(engine: InferEngine, bpe: &'b Bpe, sampler: Sampler, limits: Limits, ctx: usize) -> Self {
        Self { engine, bpe, encoder: bpe.encoder(), sampler, limits, ctx, tokens: vec![BOS], cached: 0 }
    }

    /// The user's turn `text` and the assistant's reply.
    pub fn turn(&mut self, text: &str) -> io::Result<Reply> {
        let started = Instant::now();
        let mut turn = vec![USER];
        self.encoder.text(text, &mut turn);
        turn.extend([END_OF_TURN, ASSISTANT]);
        if self.tokens.len() + turn.len() > self.ctx {
            let msg = format!("the conversation would exceed the model's context of {} tokens; start a new conversation", self.ctx);
            return Err(io::Error::new(io::ErrorKind::InvalidInput, msg));
        }
        self.tokens.extend(turn);
        let mut logits = self.engine.extend(&self.tokens[self.cached..], self.cached)?;
        self.cached = self.tokens.len();
        let mut reply = Vec::new();
        let stop = loop {
            if reply.len() == self.limits.max_new {
                break Stop::NewTokens;
            }
            if started.elapsed().as_secs_f64() > self.limits.max_seconds {
                break Stop::Time;
            }
            let token = self.sampler.next(&logits);
            if token == END_OF_TURN {
                break Stop::EndOfTurn;
            }
            if (BOS..FIRST_MERGE).contains(&token) {
                break Stop::Special;
            }
            reply.push(token);
            self.tokens.push(token);
            if self.cached == self.ctx {
                break Stop::Context;
            }
            logits = self.engine.extend(&[token], self.cached)?;
            self.cached += 1;
        };
        // The turn ends in the conversation whatever stopped the reply; the
        // next turn feeds the end to the cache.
        self.tokens.push(END_OF_TURN);
        let text = String::from_utf8_lossy(&self.bpe.decode(&reply).map_err(io::Error::other)?).into_owned();
        Ok(Reply { text, tokens: reply.len(), stop, seconds: started.elapsed().as_secs_f64() })
    }
}
