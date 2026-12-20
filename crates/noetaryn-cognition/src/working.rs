// SPDX-License-Identifier: Apache-2.0
//! The bounded token working context of one language conversation.

use std::io;

use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};

use crate::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};

/// An ordered context with a fixed token capacity. The prefix acknowledged
/// by the language engine is cached; the suffix still needs to be encoded
/// by the engine. Role boundaries are introduced only by this context.
#[derive(Debug)]
pub struct WorkingContext {
    tokenizer: Digest,
    vocabulary: u32,
    capacity: usize,
    tokens: Vec<u32>,
    cached: usize,
    open_turn: bool,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

impl WorkingContext {
    pub fn new(tokenizer: Digest, vocabulary: u32, capacity: usize) -> io::Result<Self> {
        if capacity < 5 || vocabulary < FIRST_MERGE {
            return Err(invalid("a conversation needs a role-aware vocabulary and at least five context tokens"));
        }
        Ok(Self { tokenizer, vocabulary, capacity, tokens: vec![BOS], cached: 0, open_turn: false })
    }

    /// Begin a user turn and reserve the assistant's end-of-turn marker.
    /// Rejection leaves the previous context and cache position intact.
    pub fn begin_turn(&mut self, message: CognitiveMessage<'_>) -> io::Result<()> {
        if self.open_turn {
            return Err(invalid("the previous conversation turn is still open"));
        }
        let Representation::BpeTokens { tokenizer, ids } = message.route(LANGUAGE_COMPONENT)? else {
            return Err(invalid("the language working context accepts token representations"));
        };
        if tokenizer != self.tokenizer || ids.iter().any(|&id| !self.text_token(id)) {
            return Err(invalid("the token representation has a different tokenizer or invalid text token"));
        }
        // USER, user's END_OF_TURN, ASSISTANT, reserved assistant END_OF_TURN.
        if self.capacity - self.tokens.len() < ids.len().saturating_add(4) {
            return Err(invalid(format!("the conversation would exceed the model's context of {} tokens; start a new conversation", self.capacity)));
        }
        self.tokens.push(USER);
        self.tokens.extend_from_slice(&ids);
        self.tokens.extend([END_OF_TURN, ASSISTANT]);
        self.open_turn = true;
        Ok(())
    }

    fn text_token(&self, id: u32) -> bool {
        id < self.vocabulary && !(BOS..FIRST_MERGE).contains(&id)
    }

    /// The position from which the receiving engine must extend its cache.
    pub fn cached(&self) -> usize {
        self.cached
    }

    /// Tokens that have not yet been acknowledged by the receiving engine.
    pub fn pending(&self) -> &[u32] {
        &self.tokens[self.cached..]
    }

    /// Acknowledge the current suffix only after the language engine succeeds.
    pub fn mark_cached(&mut self) {
        self.cached = self.tokens.len();
    }

    /// Space for generated text, always leaving the end-of-turn marker.
    pub fn reply_room(&self) -> usize {
        if self.open_turn { self.capacity - self.tokens.len() - 1 } else { 0 }
    }

    pub fn push_reply(&mut self, token: u32) -> io::Result<()> {
        if self.reply_room() == 0 || !self.text_token(token) {
            return Err(invalid("reply token exceeds the working context or is a role boundary"));
        }
        self.tokens.push(token);
        Ok(())
    }

    /// Close the assistant turn with the space reserved at its beginning.
    pub fn finish_turn(&mut self) -> io::Result<()> {
        if !self.open_turn {
            return Err(invalid("there is no open conversation turn"));
        }
        self.tokens.push(END_OF_TURN);
        self.open_turn = false;
        Ok(())
    }
}
