// SPDX-License-Identifier: Apache-2.0
//! Training configuration and state, step records, events and the [`Stepper`] backend interface.

use std::io::{self};

use serde::{Deserialize, Serialize};

use crate::evaluation::scoring::{language, LanguageMetrics, ModelScorer};
use crate::model::{Layout, ModelConfig};
use crate::support::rng::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub model: ModelConfig,
    pub seed: u64,
    pub steps: u64,
    pub batch_sequences: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip: f32,
    pub log_every: u64,
    pub eval_every: u64,
    pub checkpoint_every: u64,
}

impl TrainConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.model.validate()?;
        if self.batch_sequences == 0 {
            return Err("batch must be positive".into());
        }
        if self.steps == 0 || self.lr <= 0.0 || self.min_lr < 0.0 || self.min_lr > self.lr {
            return Err("steps must be positive and 0 <= min_lr <= lr".into());
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err("betas must be in [0, 1)".into());
        }
        Ok(())
    }

    /// Linear warmup, then cosine decay to `min_lr` at the last step.
    pub fn lr_at(&self, step: u64) -> f32 {
        if step < self.warmup_steps {
            return self.lr * (step + 1) as f32 / self.warmup_steps as f32;
        }
        let span = (self.steps - self.warmup_steps).max(1) as f64;
        let progress = ((step - self.warmup_steps) as f64 / span).min(1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.lr - self.min_lr) * cosine as f32
    }
}

/// Training documents packed into one token stream in a seed-determined
/// document order (u16 storage: the vocabulary is far below 65,536).
#[derive(Debug, Clone)]
pub struct TokenStream {
    pub(super) tokens: Vec<u16>,
}

impl TokenStream {
    pub fn pack(mut docs: Vec<Vec<u32>>, seed: u64) -> Self {
        Rng::stream(seed, "document-order").shuffle(&mut docs);
        let tokens = docs.iter().flatten().map(|&t| u16::try_from(t).expect("token exceeds u16")).collect();
        Self { tokens }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn window(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.tokens[start..start + len].iter().map(|&t| u32::from(t)));
    }
}

#[derive(Debug, Clone)]
pub struct TrainState {
    pub step: u64,
    pub params: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub sampler: Rng,
}

impl TrainState {
    pub fn fresh(layout: &Layout, seed: u64) -> Self {
        Self {
            step: 0,
            params: layout.init(seed),
            m: vec![0.0; layout.total],
            v: vec![0.0; layout.total],
            sampler: Rng::stream(seed, "batches"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: u64,
    pub loss: f64,
    pub lr: f32,
    pub grad_norm: f64,
    pub tokens_per_second: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidRecord {
    pub step: u64,
    pub english_valid: LanguageMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Step(StepRecord),
    Valid(ValidRecord),
    Checkpoint { step: u64, sha256: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummary {
    pub start_step: u64,
    pub final_step: u64,
    pub parameters: usize,
    pub tokens_trained: u64,
    pub seconds: f64,
    pub tokens_per_second: f64,
    pub approx_train_flops: f64,
    pub threads: usize,
    /// Training backend; absent in summaries written before it was recorded
    /// (those runs used the CPU reference).
    #[serde(default)]
    pub backend: String,
    pub final_train_loss: f64,
    pub final_valid: Option<LanguageMetrics>,
}

/// One optimizer step: the batch gradient of the mean next-token NLL,
/// global-norm clipping and a decoupled-weight-decay AdamW update. A backend
/// may keep parameters and moments elsewhere (device memory) between
/// [`Stepper::sync`] calls.
pub trait Stepper {
    /// `windows` holds `batch_sequences` windows of `ctx + 1` tokens. Uses
    /// `state.step` for bias correction and `lr` as the step's learning rate;
    /// does not advance `state.step`. Returns the summed NLL (nats) and the
    /// pre-clip gradient norm.
    fn step(&mut self, windows: &[u32], state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)>;
    /// Makes `state.params`, `state.m` and `state.v` current.
    fn sync(&mut self, state: &mut TrainState) -> io::Result<()>;
    /// Short backend description recorded in the run summary.
    fn backend(&self) -> String;
    /// English metrics on `docs` of the model in `state`, which [`Stepper::sync`]
    /// made current. Scores on `threads` CPU threads unless the backend
    /// scores where the weights are.
    fn language(&mut self, layout: &Layout, state: &TrainState, docs: &[String], threads: usize) -> io::Result<LanguageMetrics> {
        language(&mut ModelScorer { layout, params: &state.params }, docs, threads)
    }
}
