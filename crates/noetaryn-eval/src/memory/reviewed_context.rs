// SPDX-License-Identifier: Apache-2.0
//! Shared whole-record context assembly under declared byte and token ceilings.

use std::fmt::Write;
use std::io;

use noetaryn_catalog::ReviewStatus;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;

use crate::custody::invalid;

use super::frozen::{bounded_fresh_query, FrozenContextSpec};

#[derive(Debug, Default)]
pub(super) struct ContextUse {
    pub prompt: Vec<u32>,
    pub included: Vec<Digest>,
    pub considered_records: u64,
    pub considered_bytes: u64,
    pub included_bytes: u64,
    pub supported: u64,
    pub uncertain: u64,
    pub disputed: u64,
    pub byte_limit_reached: bool,
    pub token_limit_reached: bool,
    pub seconds: f64,
}

pub(super) struct ReviewedContext {
    text: String,
    pub used: ContextUse,
}

impl ReviewedContext {
    pub fn new(heading: &str, offline: &[u32]) -> Self {
        Self { text: heading.into(), used: ContextUse { prompt: offline.to_vec(), ..ContextUse::default() } }
    }
}

pub(super) struct ContextBudget<'a> {
    pub candidate: &'a FrozenContextSpec,
    pub bpe: &'a Bpe,
    pub max_context_bytes: u64,
    pub max_total_context_bytes: u64,
    pub total_context_bytes: u64,
}

impl ContextBudget<'_> {
    pub fn offline(&self, question: &str) -> io::Result<Vec<u32>> {
        bounded_fresh_query(self.bpe, self.candidate, question)?
            .ok_or_else(|| invalid("private memory question exceeds its reserved context budget"))
    }

    /// Preserve the full canonical record and human review metadata. A
    /// failed append leaves the previous complete prompt available.
    pub fn append(&mut self, context: &mut ReviewedContext, label: &str, manifest: Digest,
                  status: ReviewStatus, record: &[u8], question: &str) -> io::Result<bool> {
        let used = &mut context.used;
        let size = record.len() as u64;
        if size > self.max_context_bytes - used.considered_bytes {
            used.byte_limit_reached = true;
            return Ok(false);
        }
        if size > self.max_total_context_bytes - self.total_context_bytes {
            return Err(invalid("private memory recall exceeds its registered total context-byte budget"));
        }
        self.total_context_bytes += size;
        used.considered_bytes += size;
        used.considered_records += 1;
        let text = std::str::from_utf8(record).map_err(|_| invalid("private reviewed context record is not UTF-8"))?;
        writeln!(&mut context.text, "{label} {manifest} review={}", status.as_str()).map_err(io::Error::other)?;
        context.text.push_str(text);
        context.text.push('\n');
        let message = format!("{}Question:\n{question}", context.text);
        let Some(prompt) = bounded_fresh_query(self.bpe, self.candidate, &message)? else {
            used.token_limit_reached = true;
            return Ok(false);
        };
        used.prompt = prompt;
        used.included.push(manifest);
        used.included_bytes += size;
        match status {
            ReviewStatus::Supported => used.supported += 1,
            ReviewStatus::Uncertain => used.uncertain += 1,
            ReviewStatus::Disputed => used.disputed += 1,
        }
        Ok(true)
    }
}
