// SPDX-License-Identifier: Apache-2.0
//! A frozen candidate of either architecture family, read from checkpoint
//! bytes by the format their metadata declare. The candidate-side harness
//! and the independent evaluator load candidates through this one reader.

use std::fmt;
use std::io;

use noetaryn_store::formats::safetensors::Safetensors;
use serde_json::{json, Value};

use crate::training::backbone::{load_backbone_checkpoint, LoadedBackbone, BACKBONE_CHECKPOINT_FORMAT};
use crate::training::{load_frozen_checkpoint, FrozenCheckpoint};

/// Sequences per pass of the backbone's device scorer: fixed, so that a
/// score does not depend on the device's memory.
pub const BACKBONE_DEVICE_SEQUENCES: usize = 8;

pub enum Candidate {
    Transformer(Box<FrozenCheckpoint>),
    Backbone(Box<LoadedBackbone>),
}

impl fmt::Debug for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let family = match self {
            Self::Transformer(_) => "Transformer",
            Self::Backbone(_) => "Backbone",
        };
        f.debug_struct("Candidate").field("family", &family).field("record", &self.record()).finish()
    }
}

impl Candidate {
    pub fn load(bytes: &[u8]) -> io::Result<Self> {
        let header = Safetensors::parse(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        if header.metadata.get("format").map(String::as_str) == Some(BACKBONE_CHECKPOINT_FORMAT) {
            return Ok(Self::Backbone(Box::new(load_backbone_checkpoint(bytes)?)));
        }
        Ok(Self::Transformer(Box::new(load_frozen_checkpoint(bytes)?)))
    }

    pub fn ctx(&self) -> usize {
        match self {
            Self::Transformer(c) => c.layout.config.ctx,
            Self::Backbone(b) => b.config.backbone.ctx,
        }
    }

    /// The exams and probes are in tokenizer v1.
    pub fn require_tokenizer_v1(&self) -> io::Result<()> {
        match self {
            Self::Transformer(c) => c.config.require_tokenizer_v1(),
            Self::Backbone(b) => match b.config.tokenizer {
                None => Ok(()),
                Some(t) => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("the exam is in tokenizer v1; the model was trained with tokenizer {t}"))),
            },
        }
    }

    /// The candidate's identity in a score record.
    pub fn record(&self) -> Value {
        match self {
            Self::Transformer(c) => json!({"parameters": c.layout.total, "model": c.config.model, "train_seed": c.config.seed, "train_steps": c.config.steps, "checkpoint_step": c.step}),
            Self::Backbone(b) => json!({"parameters": b.layout.parameters(), "backbone": b.config.backbone, "train_seed": b.config.seed, "train_steps": b.config.steps, "checkpoint_step": b.state.step, "device_sequences": BACKBONE_DEVICE_SEQUENCES}),
        }
    }
}
