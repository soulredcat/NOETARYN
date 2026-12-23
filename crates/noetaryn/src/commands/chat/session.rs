// SPDX-License-Identifier: Apache-2.0
//! One conversation: each user turn framed with the statements retrieved
//! for it, encoded with role tokens and extending the sequence in the
//! engine's cache; the reply is bounded by explicit limits, then assessed:
//! a reply that contradicts an exact value is replaced by it.

use std::borrow::Cow;
use std::io;
use std::time::Instant;

use noetaryn_cognition::answer::{assess, frame, Assessment};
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
    /// The previous user turn, which a follow-up question may lean on.
    previous: Option<String>,
}

/// A reply and what the Brain can say for it.
pub struct Answer {
    pub reply: Reply,
    pub assessment: Assessment,
}

impl<'b> Session<'b> {
    pub fn new(engine: InferEngine, bpe: &'b Bpe, tokenizer: Digest, sampler: Sampler, limits: Limits, ctx: usize) -> io::Result<Self> {
        let context = WorkingContext::new(tokenizer, bpe.vocab_size(), ctx)?;
        Ok(Self { decoder: Decoder::new(engine, bpe, sampler, limits), encoder: bpe.encoder(), tokenizer, context, previous: None })
    }

    /// The user's turn `text` and the assistant's assessed reply.
    pub fn turn(&mut self, request: CognitiveMessage<'_>, memory: &Memory) -> io::Result<Answer> {
        let started = Instant::now();
        let Representation::Text { text } = request.route(LANGUAGE_COMPONENT)? else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the language encoder accepts text"));
        };
        let context = self.previous.as_ref().map_or_else(|| text.to_string(), |p| format!("{p}\n{text}"));
        let at = i64::try_from(unix_ms()?).map_err(io::Error::other)?;
        let retrieved = memory.retrieve(&text, self.previous.as_deref(), at);
        let mut ids = Vec::new();
        self.encoder.text(&frame(&text, &retrieved, memory.recall(&context)), &mut ids);
        let encoded = CognitiveMessage::new(LANGUAGE_COMPONENT, Representation::BpeTokens { tokenizer: self.tokenizer, ids: Cow::Owned(ids) })?;
        self.context.begin_turn(encoded)?;
        let decoded = self.decoder.generate(self.context.pending(), self.context.cached(), self.context.reply_room(), started)?;
        for token in decoded.token_ids {
            self.context.push_reply(token)?;
        }
        self.context.mark_cached();
        // Close the assistant turn; the next turn feeds its end marker to the cache.
        self.context.finish_turn()?;
        let assessment = assess(&text, &context, &decoded.reply.text, &retrieved);
        let mut reply = decoded.reply;
        if let (true, Some(value)) = (assessment.corrected, &assessment.exact) {
            reply.text = format!("The exact value is {value}.");
        }
        self.previous = Some(text.into_owned());
        Ok(Answer { reply, assessment })
    }
}
