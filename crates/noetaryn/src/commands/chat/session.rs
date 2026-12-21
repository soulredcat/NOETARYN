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
use noetaryn_tokenizer::bpe::{Bpe, Encoder};

use super::*;

use crate::decoder::{Decoder, Reply};

pub struct Session<'b> {
    decoder: Decoder<'b>,
    encoder: Encoder<'b>,
    tokenizer: Digest,
    context: WorkingContext,
}

impl<'b> Session<'b> {
    pub fn new(engine: InferEngine, bpe: &'b Bpe, tokenizer: Digest, sampler: Sampler, limits: Limits, ctx: usize) -> io::Result<Self> {
        let context = WorkingContext::new(tokenizer, bpe.vocab_size(), ctx)?;
        Ok(Self { decoder: Decoder::new(engine, bpe, sampler, limits), encoder: bpe.encoder(), tokenizer, context })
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
        let decoded = self.decoder.generate(self.context.pending(), self.context.cached(), self.context.reply_room(), started)?;
        for token in decoded.token_ids {
            self.context.push_reply(token)?;
        }
        self.context.mark_cached();
        // Close the assistant turn; the next turn feeds its end marker to the cache.
        self.context.finish_turn()?;
        Ok(decoded.reply)
    }
}
