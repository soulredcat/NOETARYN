// SPDX-License-Identifier: Apache-2.0
//! The configuration of a backbone training run.

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::backbone::{BackboneConfig, Hybrid, Objective};
use crate::training::mixture::MixtureConfig;
use super::schedule::Schedule;
use crate::training::CorpusInput;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackboneTrainConfig {
    pub backbone: BackboneConfig,
    pub optimizer: Hybrid,
    pub objective: Objective,
    pub seed: u64,
    pub steps: u64,
    pub batch_sequences: usize,
    /// Sequences per micro-batch; a batch is a whole number of them, and
    /// they fix the summation order of its gradient.
    pub micro_batch: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    /// The learning-rate schedule; a cosine when absent.
    #[serde(default, skip_serializing_if = "Schedule::is_cosine")]
    pub schedule: Schedule,
    pub log_every: u64,
    pub eval_every: u64,
    pub checkpoint_every: u64,
    /// Identity of the tokenizer of the training data; absent for the
    /// byte tokenizer v1 of synthetic datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<Digest>,
    /// The token manifest and validation split, for corpus data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<CorpusInput>,
    /// How the run mixes the branches of its knowledge tree; without it, it
    /// samples windows from one stream of every selected document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<MixtureConfig>,
}

impl BackboneTrainConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.backbone.validate()?;
        if self.micro_batch == 0 || self.batch_sequences == 0 || !self.batch_sequences.is_multiple_of(self.micro_batch) {
            return Err(format!("a batch of {} sequences must be a positive multiple of micro-batches of {}", self.batch_sequences, self.micro_batch));
        }
        let positive = |v: f32| v > 0.0 && v.is_finite();
        let unit = |v: f32| (0.0..1.0).contains(&v);
        if self.steps == 0 || !positive(self.lr) || !(0.0..=self.lr).contains(&self.min_lr) {
            return Err("steps must be positive and 0 <= min_lr <= lr, lr > 0".into());
        }
        let o = self.optimizer;
        if !unit(o.momentum) || !unit(o.beta1) || !unit(o.beta2) || !positive(o.eps) || !positive(o.grad_clip) || !(0.0..f32::INFINITY).contains(&o.weight_decay) || o.newton_schulz_steps == 0 {
            return Err("optimizer: momentum and betas in [0, 1), eps and clip positive, decay non-negative, at least one Newton-Schulz step".into());
        }
        self.schedule.validate(self.steps, self.warmup_steps)?;
        if let Some(m) = &self.mixture {
            m.validate()?;
        }
        let w = self.objective;
        if !(0.0..f64::INFINITY).contains(&w.entropy) || !(0.0..f64::INFINITY).contains(&w.deep_supervision) {
            return Err("objective weights must be finite and non-negative".into());
        }
        Ok(())
    }

    /// Learning rate of the update at `step`.
    pub fn lr_at(&self, step: u64) -> f32 {
        self.schedule.lr(step, self.steps, self.warmup_steps, self.lr, self.min_lr)
    }
}
