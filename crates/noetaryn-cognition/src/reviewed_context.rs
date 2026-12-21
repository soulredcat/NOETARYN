// SPDX-License-Identifier: Apache-2.0
//! Shared whole-record context assembly under declared byte and token ceilings.

use std::fmt::Write;
use std::io;

use crate::reviewed::ReviewStatus;
use crate::working::WorkingContext;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;

use crate::reviewed::invalid;

#[derive(Debug, Default)]
pub struct ContextUse {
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

#[derive(Debug)]
pub struct ReviewedContext {
    text: String,
    used: ContextUse,
}

impl ReviewedContext {
    pub fn new(heading: &str, offline: &[u32]) -> Self {
        Self { text: heading.into(), used: ContextUse { prompt: offline.to_vec(), ..ContextUse::default() } }
    }

    pub fn finish(mut self, seconds: f64) -> ContextUse {
        self.used.seconds = seconds;
        self.used
    }
}

#[derive(Debug)]
pub struct ContextBudget<'a> {
    bpe: &'a Bpe,
    capacity: usize,
    max_reply_tokens: usize,
    max_context_bytes: u64,
    max_total_context_bytes: u64,
    total_context_bytes: u64,
}

impl<'a> ContextBudget<'a> {
    pub fn new(bpe: &'a Bpe, capacity: usize, max_reply_tokens: usize, max_context_bytes: u64,
               max_total_context_bytes: u64) -> io::Result<Self> {
        if capacity < 5 || max_reply_tokens == 0 || max_reply_tokens > capacity - 5 || max_context_bytes == 0
            || max_context_bytes > max_total_context_bytes {
            return Err(invalid("invalid reviewed context and reply budget"));
        }
        Ok(Self { bpe, capacity, max_reply_tokens, max_context_bytes, max_total_context_bytes, total_context_bytes: 0 })
    }

    pub fn total_context_bytes(&self) -> u64 {
        self.total_context_bytes
    }

    pub fn offline(&self, question: &str) -> io::Result<Vec<u32>> {
        WorkingContext::bounded_fresh_query(self.bpe, self.capacity, self.max_reply_tokens, question)?
            .ok_or_else(|| invalid("memory question exceeds its reserved context budget"))
    }

    /// Check the next record's verified logical size before opening its bytes.
    /// A condition stop consumes no bytes and changes no admitted prompt.
    pub fn can_consider(&self, context: &mut ReviewedContext, size: u64) -> io::Result<bool> {
        if size > self.max_context_bytes - context.used.considered_bytes {
            context.used.byte_limit_reached = true;
            return Ok(false);
        }
        if size > self.max_total_context_bytes - self.total_context_bytes {
            return Err(invalid("memory recall exceeds its registered total context-byte budget"));
        }
        Ok(true)
    }

    /// Preserve the full canonical record and human review metadata. A
    /// failed append leaves the previous complete prompt available.
    pub fn append(&mut self, context: &mut ReviewedContext, label: &str, manifest: Digest,
                  status: ReviewStatus, record: &[u8], question: &str) -> io::Result<bool> {
        let size = record.len() as u64;
        if !self.can_consider(context, size)? {
            return Ok(false);
        }
        let used = &mut context.used;
        self.total_context_bytes += size;
        used.considered_bytes += size;
        used.considered_records += 1;
        let text = std::str::from_utf8(record).map_err(|_| invalid("private reviewed context record is not UTF-8"))?;
        writeln!(&mut context.text, "{label} {manifest} review={}", status.as_str()).map_err(io::Error::other)?;
        context.text.push_str(text);
        context.text.push('\n');
        let message = format!("{}Question:\n{question}", context.text);
        let Some(prompt) = WorkingContext::bounded_fresh_query(self.bpe, self.capacity, self.max_reply_tokens, &message)? else {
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
