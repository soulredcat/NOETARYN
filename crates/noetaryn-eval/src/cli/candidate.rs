// SPDX-License-Identifier: Apache-2.0
//! A frozen candidate of either architecture family, read from checkpoint
//! bytes by the format their metadata declare, and scored on an exam on the
//! CPU reference or on the device.

use std::io;

use noetaryn_eval::custody::invalid;
use noetaryn_eval::exam::{self, Exam, ExamMetrics};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::backbone::BackboneScorer;
use noetaryn_learn::evaluation::scoring::{AnswerInterface, ModelScorer};
use noetaryn_learn::training::backbone::{load_backbone_checkpoint, LoadedBackbone, BACKBONE_CHECKPOINT_FORMAT};
use noetaryn_learn::training::{load_frozen_checkpoint, FrozenCheckpoint};
use noetaryn_store::formats::safetensors::Safetensors;
use serde_json::{json, Value};

/// Sequences per pass of the backbone's device scorer: fixed, so that a
/// score does not depend on the device's memory.
const BACKBONE_SEQUENCES: usize = 8;

pub(super) enum Candidate {
    Transformer(Box<FrozenCheckpoint>),
    Backbone(Box<LoadedBackbone>),
}

impl Candidate {
    pub(super) fn load(bytes: &[u8]) -> io::Result<Self> {
        let header = Safetensors::parse(bytes).map_err(|e| invalid(e.to_string()))?;
        if header.metadata.get("format").map(String::as_str) == Some(BACKBONE_CHECKPOINT_FORMAT) {
            return Ok(Self::Backbone(Box::new(load_backbone_checkpoint(bytes)?)));
        }
        Ok(Self::Transformer(Box::new(load_frozen_checkpoint(bytes)?)))
    }

    pub(super) fn ctx(&self) -> usize {
        match self {
            Self::Transformer(c) => c.layout.config.ctx,
            Self::Backbone(b) => b.config.backbone.ctx,
        }
    }

    /// The exams are in tokenizer v1.
    pub(super) fn require_tokenizer_v1(&self) -> io::Result<()> {
        match self {
            Self::Transformer(c) => c.config.require_tokenizer_v1(),
            Self::Backbone(b) => match b.config.tokenizer {
                None => Ok(()),
                Some(t) => Err(invalid(format!("the exam is in tokenizer v1; the model was trained with tokenizer {t}"))),
            },
        }
    }

    /// The candidate's identity in a score record.
    pub(super) fn record(&self) -> Value {
        match self {
            Self::Transformer(c) => json!({"parameters": c.layout.total, "model": c.config.model, "train_seed": c.config.seed, "train_steps": c.config.steps, "checkpoint_step": c.step}),
            Self::Backbone(b) => json!({"parameters": b.layout.parameters(), "backbone": b.config.backbone, "train_seed": b.config.seed, "train_steps": b.config.steps, "checkpoint_step": b.state.step, "device_sequences": BACKBONE_SEQUENCES}),
        }
    }

    pub(super) fn score(&self, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, scoring: Scoring, threads: usize) -> io::Result<ExamMetrics> {
        match (self, scoring) {
            (Self::Transformer(c), Scoring::Cpu) => exam::score(&mut ModelScorer { layout: &c.layout, params: &c.params }, exam, interface, max_answer_tokens, threads),
            (Self::Transformer(c), Scoring::Cuda) => {
                let mut device = InferEngine::new(&c.layout, &c.params, 0, EVALUATION_SHARE).map_err(io::Error::from)?;
                exam::score(&mut device, exam, interface, max_answer_tokens, threads)
            }
            (Self::Backbone(b), Scoring::Cpu) => exam::score(&mut BackboneScorer { layout: &b.layout, params: &b.state.params }, exam, interface, max_answer_tokens, threads),
            (Self::Backbone(b), Scoring::Cuda) => {
                let mut device = BackboneInference::new(0, &b.layout, &b.state.params, BACKBONE_SEQUENCES)?;
                exam::score(&mut device, exam, interface, max_answer_tokens, threads)
            }
        }
    }
}
