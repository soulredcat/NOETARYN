// SPDX-License-Identifier: Apache-2.0
//! The bounded token working context of one language conversation.

use std::borrow::Cow;
use std::io::{self, BufRead};

use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::{Bpe, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};

use crate::conversation::{visit_record, RecordSummary, RecordTurn};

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

    /// Replay the exact text of a complete, timestamped historical record
    /// through the receiving tokenizer and the same role and capacity checks
    /// as an interactive conversation. The caller supplies the record identity
    /// and is responsible for its approval and current access.
    pub fn replay_record(bpe: &Bpe, capacity: usize, expected: Digest, reader: impl BufRead,
                         max_line_bytes: usize) -> io::Result<(Self, RecordSummary)> {
        let (context, report) = Self::replay_bounded(bpe, capacity, expected, reader, max_line_bytes)?;
        Ok((context.ok_or_else(|| invalid("historical record exceeds the receiving working context capacity"))?, report))
    }

    /// Verify the entire approved historical record even if it exceeds the
    /// receiving context. Once it cannot fit, stop storing tokens while
    /// finishing the streaming record and identity checks.
    pub fn replay_bounded(bpe: &Bpe, capacity: usize, expected: Digest, reader: impl BufRead,
                          max_line_bytes: usize) -> io::Result<(Option<Self>, RecordSummary)> {
        let mut context = Some(Self::new(bpe.digest(), bpe.vocab_size(), capacity)?);
        let mut encoder = bpe.encoder();
        let report = visit_record(reader, max_line_bytes, |turn| {
            if let Some(current) = &mut context {
                match turn {
                    RecordTurn::User { text, .. } => {
                        let mut ids = Vec::new();
                        encoder.text(text, &mut ids);
                        if current.capacity - current.tokens.len() < ids.len().saturating_add(4) {
                            context = None;
                        } else {
                            current.begin_turn(CognitiveMessage::new(LANGUAGE_COMPONENT,
                                Representation::BpeTokens { tokenizer: current.tokenizer, ids: Cow::Owned(ids) })?)?;
                        }
                    }
                    RecordTurn::Assistant { text, .. } => {
                        let mut ids = Vec::new();
                        encoder.text(text, &mut ids);
                        if ids.len() > current.reply_room() {
                            context = None;
                        } else {
                            for id in ids {
                                current.push_reply(id)?;
                            }
                            current.finish_turn()?;
                        }
                    }
                }
            }
            Ok(())
        })?;
        if report.record_sha256 != expected || !report.complete_pairs || !report.timestamps_complete
            || !report.timestamps_monotonic || report.user_turns == 0 {
            return Err(invalid("historical record is incomplete or differs from its approved identity"));
        }
        Ok((context, report))
    }

    /// Append a closed, freshly replayed history without its leading BOS.
    /// A failed append leaves the receiving context and cache unchanged.
    pub fn append_history(&mut self, history: &Self) -> io::Result<()> {
        if self.open_turn || history.open_turn || history.cached != 0
            || history.tokenizer != self.tokenizer || history.vocabulary != self.vocabulary {
            return Err(invalid("history requires closed contexts with the same tokenizer and an unacknowledged history"));
        }
        let tail = &history.tokens[1..];
        if tail.len() > self.capacity - self.tokens.len() {
            return Err(invalid("history exceeds the receiving working context capacity"));
        }
        self.tokens.extend_from_slice(tail);
        Ok(())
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

    /// Frame a final user query after any complete historical turns, with
    /// room reserved for the full reply and its closing marker.
    pub fn frame_final_query(self, bpe: &Bpe, query: &str, max_reply_tokens: usize) -> io::Result<Vec<u32>> {
        let mut ids = Vec::new();
        bpe.encoder().text(query, &mut ids);
        self.frame_final_tokens(bpe.digest(), ids, max_reply_tokens)
    }

    /// Frame an entire fresh user message only when its text, roles, reply
    /// allowance and closing marker all fit. No partial message is admitted.
    pub fn bounded_fresh_query(bpe: &Bpe, capacity: usize, max_reply_tokens: usize, text: &str) -> io::Result<Option<Vec<u32>>> {
        let mut ids = Vec::new();
        bpe.encoder().text(text, &mut ids);
        if ids.len().saturating_add(5).saturating_add(max_reply_tokens) > capacity {
            return Ok(None);
        }
        let context = Self::new(bpe.digest(), bpe.vocab_size(), capacity)?;
        context.frame_final_tokens(bpe.digest(), ids, max_reply_tokens).map(Some)
    }

    fn frame_final_tokens(mut self, tokenizer: Digest, ids: Vec<u32>, max_reply_tokens: usize) -> io::Result<Vec<u32>> {
        if self.cached != 0 {
            return Err(invalid("a prepared prompt requires an unacknowledged context"));
        }
        self.begin_turn(CognitiveMessage::new(LANGUAGE_COMPONENT,
            Representation::BpeTokens { tokenizer, ids: Cow::Owned(ids) })?)?;
        if self.reply_room() < max_reply_tokens {
            return Err(invalid("the final query exceeds its reserved reply budget"));
        }
        Ok(self.tokens)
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
