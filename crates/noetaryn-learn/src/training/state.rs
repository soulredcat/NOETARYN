// SPDX-License-Identifier: Apache-2.0
//! Training configuration and state, step records, events and the [`Stepper`] backend interface.

use std::io::{self};

use noetaryn_store::formats::tree::Selection;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::corpus::tokenizer;
use crate::evaluation::scoring::{language_tokens, LanguageMetrics, ModelScorer, TokenDocs};
use crate::evaluation::windows::dialogue_tokens;
use crate::model::{Layout, ModelConfig};
use super::mixture::MixtureRecord;
use super::StepBatch;
use crate::support::rng::Rng;

/// The immutable token-manifest input of a run: the manifest, the branches
/// of its knowledge tree the run reads, and the validation split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusInput {
    pub token_manifest: Digest,
    pub selection: Selection,
    pub valid_per_million: u32,
}

/// The versioned sampling plan for assistant-answer windows sharing a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialoguePacking { BestFitV1 }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Identity of the tokenizer of the training data. Absent for tokenizer
    /// v1, the tokenizer of every run before B1, so those records keep
    /// their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<Digest>,
    /// Sequences per micro-batch, when the run pins them. Absent, the engine
    /// plans them from the device's total memory, as for every run before
    /// B1. A pinned value keeps the summation order of a run that its
    /// device's free memory decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub micro_batch: Option<usize>,
    /// Fixed number of simultaneous document-validation sequences, when
    /// the experiment pins a workspace smaller than the default plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_sequences: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<CorpusInput>,
    /// The base checkpoint of an assistant-answer fine-tuning run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialogue_base: Option<Digest>,
    /// Absent for the one-window-per-row sampler of earlier checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialogue_packing: Option<DialoguePacking>,
    /// Rows per million of a packed tuning batch drawn from the whole token
    /// manifest with every next token a target: replay of general language,
    /// so tuning does not overwrite it. Absent, every row is a pack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_per_million: Option<u32>,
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
        if self.micro_batch.is_some_and(|m| m == 0 || !self.batch_sequences.is_multiple_of(m)) {
            return Err("the micro-batch must divide the batch".into());
        }
        if self.validation_sequences.is_some_and(|n| n == 0 || n > 4096) {
            return Err("validation sequences must be in 1..=4096".into());
        }
        if self.tokenizer == Some(tokenizer::digest()) {
            return Err("tokenizer v1 is recorded by its absence".into());
        }
        if !self.model.steps.is_shared() && self.tokenizer.is_some() {
            return Err("isolated trace steps read the bytes of tokenizer v1".into());
        }
        if self.corpus.as_ref().is_some_and(|c| self.tokenizer.is_none() || c.valid_per_million > 1_000_000) {
            return Err("a corpus input requires tokenizer v2 and a valid split rate".into());
        }
        if self.dialogue_base.is_some()
            && (self.model.vocab <= noetaryn_tokenizer::bpe::END_OF_TURN as usize
                || self.corpus.as_ref().is_none_or(|c| !(1..1_000_000).contains(&c.valid_per_million)))
        {
            return Err("dialogue tuning requires tokenizer v2 and a nonempty validation split".into());
        }
        if self.dialogue_packing.is_some() && (self.dialogue_base.is_none() || !self.model.steps.is_shared() || u32::try_from(self.model.ctx).is_err()) {
            return Err("packed dialogue requires a shared-step base and supported context".into());
        }
        if self.replay_per_million.is_some_and(|r| self.dialogue_packing.is_none() || !(1..1_000_000).contains(&r)) {
            return Err("replay needs packed dialogue and a rate in 1..1000000 per million".into());
        }
        Ok(())
    }

    /// Synthetic exams are written in tokenizer v1; a model trained with
    /// another tokenizer cannot read them.
    pub fn require_tokenizer_v1(&self) -> io::Result<()> {
        match self.tokenizer {
            None => Ok(()),
            Some(t) => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("the exam is in tokenizer v1; the model was trained with tokenizer {t}"))),
        }
    }

    /// Linear warmup, then cosine decay to `min_lr` at the last step.
    pub fn lr_at(&self, step: u64) -> f32 {
        cosine_lr(step, self.steps, self.warmup_steps, self.lr, self.min_lr)
    }
}

/// Learning rate at `step` of `steps`: linear warmup over `warmup` steps to
/// `lr`, then cosine decay to `min_lr`.
pub fn cosine_lr(step: u64, steps: u64, warmup: u64, lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return lr * (step + 1) as f32 / warmup as f32;
    }
    let span = (steps - warmup).max(1) as f64;
    let progress = ((step - warmup) as f64 / span).min(1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (lr - min_lr) * cosine as f32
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
        Self::initialized(layout.init(seed), seed)
    }

    /// Starts a new optimizer and batch stream from a fixed parameter vector.
    pub fn initialized(params: Vec<f32>, seed: u64) -> Self {
        let total = params.len();
        Self {
            step: 0,
            params,
            m: vec![0.0; total],
            v: vec![0.0; total],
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supervised_tokens: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidRecord {
    pub step: u64,
    pub english_valid: LanguageMetrics,
    /// Every document of the validation split, in a run with replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general_valid: Option<LanguageMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Step(StepRecord),
    Valid(ValidRecord),
    /// The branches of a mixed run at an evaluation.
    Mixture(MixtureRecord),
    Checkpoint { step: u64, sha256: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummary {
    pub start_step: u64,
    pub final_step: u64,
    pub parameters: usize,
    pub tokens_trained: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supervised_tokens: Option<u64>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_general_valid: Option<LanguageMetrics>,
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
    fn step(&mut self, windows: &[u32], state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        self.step_targets(windows, None, state, lr)
    }
    /// An update on the mean NLL of the active targets across the whole
    /// batch. `None` scores every next token, as in base training.
    fn step_targets(&mut self, windows: &[u32], targets: Option<&[u32]>, state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        self.step_batch(StepBatch { windows, targets, slots: None }, state, lr)
    }
    /// The same update with explicit positions and attention holes when the
    /// registered sampler packs several independent windows into one row.
    fn step_batch(&mut self, batch: StepBatch<'_>, state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)>;
    /// Makes `state.params`, `state.m` and `state.v` current.
    fn sync(&mut self, state: &mut TrainState) -> io::Result<()>;
    /// Short backend description recorded in the run summary.
    fn backend(&self) -> String;
    /// English metrics on `docs` of the model in `state`, which [`Stepper::sync`]
    /// made current. Scores on `threads` CPU threads unless the backend
    /// scores where the weights are.
    fn language(&mut self, layout: &Layout, state: &TrainState, docs: &TokenDocs, threads: usize, assistant_only: bool) -> io::Result<LanguageMetrics> {
        let mut scorer = ModelScorer { layout, params: &state.params };
        if assistant_only {
            dialogue_tokens(&mut scorer, layout.config.ctx, docs, threads)
        } else {
            language_tokens(&mut scorer, docs, threads)
        }
    }
}
