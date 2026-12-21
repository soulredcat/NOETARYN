// SPDX-License-Identifier: Apache-2.0
//! Shared frozen-candidate binding and final-query framing for memory trials.

use std::borrow::Cow;
use std::io;

use noetaryn_cognition::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_learn::training::{load_frozen_checkpoint, FrozenCheckpoint};
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::custody::invalid;
use crate::protocol::Scoring;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenContextSpec {
    pub checkpoint_sha256: Digest,
    pub checkpoint_bytes: u64,
    pub tokenizer: Digest,
    pub scoring: Scoring,
    pub context_tokens: usize,
    pub max_answer_tokens: usize,
    pub max_total_positions: u64,
}

impl FrozenContextSpec {
    pub fn load_tokenizer(&self, spec: &str, merges: &[u8]) -> io::Result<Bpe> {
        if !(1..=1 << 40).contains(&self.checkpoint_bytes)
            || !(5..=65_536).contains(&self.context_tokens)
            || !(1..=256).contains(&self.max_answer_tokens) || self.max_answer_tokens >= self.context_tokens
            || !(1..=1 << 30).contains(&self.max_total_positions) {
            return Err(invalid("invalid frozen memory candidate budget"));
        }
        let bpe = Bpe::load(spec.as_bytes(), merges).map_err(|_| invalid("invalid memory candidate tokenizer"))?;
        if bpe.digest() != self.tokenizer {
            return Err(invalid("memory candidate tokenizer identity mismatch"));
        }
        Ok(bpe)
    }

    pub fn load_checkpoint(&self, bytes: &[u8], bpe: &Bpe) -> io::Result<FrozenCheckpoint> {
        if bytes.len() as u64 != self.checkpoint_bytes || Digest::of(bytes) != self.checkpoint_sha256 {
            return Err(invalid("checkpoint differs from the registered frozen candidate"));
        }
        let loaded = load_frozen_checkpoint(bytes)?;
        let cfg = &loaded.config;
        if cfg.tokenizer != Some(self.tokenizer) || cfg.model.vocab != bpe.vocab_size() as usize
            || bpe.digest() != self.tokenizer || cfg.model.ctx < self.context_tokens || !cfg.model.steps.is_shared() {
            return Err(invalid("candidate tokenizer, role interface or context does not match memory protocol"));
        }
        Ok(loaded)
    }
}

fn frame_query(mut context: WorkingContext, p: &FrozenContextSpec, ids: Vec<u32>) -> io::Result<Vec<u32>> {
    context.begin_turn(CognitiveMessage::new(LANGUAGE_COMPONENT,
        Representation::BpeTokens { tokenizer: p.tokenizer, ids: Cow::Owned(ids) })?)?;
    if context.reply_room() < p.max_answer_tokens {
        return Err(invalid("private memory prompt exceeds its reserved context budget"));
    }
    Ok(context.pending().to_vec())
}

pub(super) fn append_query(context: WorkingContext, bpe: &Bpe, p: &FrozenContextSpec, query: &str) -> io::Result<Vec<u32>> {
    let mut ids = Vec::new();
    bpe.encoder().text(query, &mut ids);
    frame_query(context, p, ids)
}

/// Frame a complete user message only if all its encoded text, role
/// boundaries, answer budget and closing marker fit the registered context.
pub(super) fn bounded_fresh_query(bpe: &Bpe, p: &FrozenContextSpec, text: &str) -> io::Result<Option<Vec<u32>>> {
    let mut ids = Vec::new();
    bpe.encoder().text(text, &mut ids);
    if ids.len().saturating_add(5 + p.max_answer_tokens) > p.context_tokens {
        return Ok(None);
    }
    let context = WorkingContext::new(p.tokenizer, bpe.vocab_size(), p.context_tokens)?;
    frame_query(context, p, ids).map(Some)
}
