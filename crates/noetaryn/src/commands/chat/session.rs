// SPDX-License-Identifier: Apache-2.0
//! One conversation: turns encoded with role tokens, each extending the
//! sequence in the engine's cache, and replies bounded by explicit limits.

use std::borrow::Cow;
use std::io;
use std::time::Instant;

use noetaryn_cognition::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::{Bpe, Encoder, BOS, END_OF_TURN, FIRST_MERGE};

use super::*;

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
    tokenizer: Digest,
    context: WorkingContext,
}

impl<'b> Session<'b> {
    pub fn new(engine: InferEngine, bpe: &'b Bpe, tokenizer: Digest, sampler: Sampler, limits: Limits, ctx: usize) -> io::Result<Self> {
        let context = WorkingContext::new(tokenizer, bpe.vocab_size(), ctx)?;
        Ok(Self { engine, bpe, encoder: bpe.encoder(), sampler, limits, tokenizer, context })
    }

    /// The user's turn `text` and the assistant's reply.
    pub fn turn(&mut self, request: CognitiveMessage<'_>) -> io::Result<Reply> {
        let started = Instant::now();
        let Representation::Text { text } = request.route(LANGUAGE_COMPONENT)? else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the language encoder accepts text"));
        };
        let mut ids = Vec::new();
        self.encoder.text(&text, &mut ids);
        let encoded = CognitiveMessage::new(LANGUAGE_COMPONENT, Representation::BpeTokens { tokenizer: self.tokenizer, ids: Cow::Owned(ids) })?;
        self.context.begin_turn(encoded)?;
        let mut logits = self.engine.extend(self.context.pending(), self.context.cached())?;
        self.context.mark_cached();
        let mut reply = Vec::new();
        let stop = loop {
            if reply.len() == self.limits.max_new {
                break Stop::NewTokens;
            }
            if started.elapsed().as_secs_f64() > self.limits.max_seconds {
                break Stop::Time;
            }
            if self.context.reply_room() == 0 {
                break Stop::Context;
            }
            let token = self.sampler.next(&logits);
            if token == END_OF_TURN {
                break Stop::EndOfTurn;
            }
            if (BOS..FIRST_MERGE).contains(&token) {
                break Stop::Special;
            }
            reply.push(token);
            self.context.push_reply(token)?;
            logits = self.engine.extend(self.context.pending(), self.context.cached())?;
            self.context.mark_cached();
        };
        // The turn ends in the conversation whatever stopped the reply; the
        // next turn feeds the end to the cache.
        self.context.finish_turn()?;
        let text = String::from_utf8_lossy(&self.bpe.decode(&reply).map_err(io::Error::other)?).into_owned();
        Ok(Reply { text, tokens: reply.len(), stop, seconds: started.elapsed().as_secs_f64() })
    }
}
