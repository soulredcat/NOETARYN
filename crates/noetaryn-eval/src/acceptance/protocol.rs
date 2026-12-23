// SPDX-License-Identifier: Apache-2.0
//! The registered form of an acceptance evaluation: the frozen candidate,
//! its tokenizer and the exam's parameters, fixed before the exam is drawn.

use std::io;

use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use super::AcceptanceSpec;
use crate::custody::{check_name, invalid};
use crate::memory::FrozenContextSpec;
use crate::protocol::Scoring;

pub const ACCEPTANCE_FORMAT: &str = "noetaryn.acceptance-protocol";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceProtocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub evaluator_sha256: Digest,
    pub checkpoint_sha256: Digest,
    pub checkpoint_bytes: u64,
    pub tokenizer: Digest,
    pub scoring: Scoring,
    pub context_tokens: usize,
    pub max_total_positions: u64,
    pub spec: AcceptanceSpec,
}

impl AcceptanceProtocol {
    pub fn frozen(&self) -> FrozenContextSpec {
        FrozenContextSpec { checkpoint_sha256: self.checkpoint_sha256, checkpoint_bytes: self.checkpoint_bytes,
            tokenizer: self.tokenizer, scoring: self.scoring, context_tokens: self.context_tokens,
            max_answer_tokens: self.spec.max_answer_tokens, max_total_positions: self.max_total_positions }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceBinding {
    pub protocol: AcceptanceProtocol,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
}

impl AcceptanceBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        let p = &self.protocol;
        check_name("acceptance protocol", &p.name, 64)?;
        if p.format != ACCEPTANCE_FORMAT || p.format_version != 1 {
            return Err(invalid("unsupported acceptance protocol"));
        }
        p.spec.validate()?;
        p.frozen().load_tokenizer(&self.tokenizer_spec_json, &self.merges)
    }
}
