// SPDX-License-Identifier: Apache-2.0
//! The conversation record schema shared by the writer and reader. Version
//! one records predating timestamps and the context field remain readable.

use std::io;

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

const FORMAT: &str = "noetaryn.chat-record";
const VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub seed: u64,
}

impl Sampling {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err("the temperature must be finite and not negative".into());
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err("top_p must be in (0, 1]".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    pub max_new: usize,
    pub max_seconds: f64,
}

impl Limits {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_new == 0 || !self.max_seconds.is_finite() || self.max_seconds <= 0.0 {
            return Err("max_new must be positive and max_seconds finite and positive".into());
        }
        Ok(())
    }
}

/// Why one assistant reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop { EndOfTurn, Special, NewTokens, Time, Context }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordHeader {
    format: String,
    format_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_unix_ms: Option<u64>,
    pub checkpoint_sha256: Digest,
    pub step: u64,
    pub tokenizer: Digest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<usize>,
    pub sampling: Sampling,
    pub limits: Limits,
}

impl RecordHeader {
    pub fn new(checkpoint_sha256: Digest, tokenizer: Digest, step: u64, created_unix_ms: u64,
               context_tokens: usize, sampling: Sampling, limits: Limits) -> io::Result<Self> {
        let header = Self { format: FORMAT.into(), format_version: VERSION, created_unix_ms: Some(created_unix_ms),
            checkpoint_sha256, step, tokenizer, context_tokens: Some(context_tokens), sampling, limits };
        header.validate()?;
        Ok(header)
    }

    pub(super) fn validate(&self) -> io::Result<()> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
        if self.format != FORMAT || self.format_version != VERSION {
            return Err(invalid("unsupported conversation record format".into()));
        }
        if self.context_tokens.is_some_and(|n| n < 5) {
            return Err(invalid("invalid recorded context capacity".into()));
        }
        self.sampling.validate().map_err(invalid)?;
        self.limits.validate().map_err(invalid)
    }
}

/// Ordered conversation records. An assistant turn records actual output
/// and measured stopping metadata, not a claim of capability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum RecordTurn {
    User { text: String, #[serde(default, skip_serializing_if = "Option::is_none")] recorded_unix_ms: Option<u64> },
    Assistant { text: String, #[serde(default, skip_serializing_if = "Option::is_none")] recorded_unix_ms: Option<u64>,
        tokens: usize, stop: Stop, seconds: f64 },
}
