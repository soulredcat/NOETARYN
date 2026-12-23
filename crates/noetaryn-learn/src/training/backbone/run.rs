// SPDX-License-Identifier: Apache-2.0
//! The deterministic training loop of the backbone and its validation.

use std::io;
use std::path::Path;
use std::time::Instant;

use noetaryn_tokenizer::bpe::BOS;
use serde::{Deserialize, Serialize};

use crate::backbone::{BackboneLayout, Loss};
use crate::evaluation::scoring::{LanguageMetrics, TokenDocs};
use crate::evaluation::windows::sliding_windows;
use crate::training::{Event, StepRecord, TokenStream, TrainState, ValidRecord, IGNORE_TARGET};

use super::{save_backbone_checkpoint, BackboneTrainConfig};

/// A compute backend of backbone training.
pub trait BackboneBackend {
    /// One update from the summed objective of `windows` (`ctx + 1` tokens
    /// each, a whole number of micro-batches), normalized per prediction,
    /// with bias correction for `step` and learning rate `lr`. Returns the
    /// batch's loss and the pre-clip gradient norm.
    fn step(&mut self, windows: &[Vec<u32>], step: u64, lr: f32) -> io::Result<(Loss, f64)>;
    /// The loss of one micro-batch of `windows` on `targets` (`ctx` per
    /// window; `IGNORE_TARGET` predicts nothing), without an update.
    fn loss(&mut self, windows: &[Vec<u32>], targets: &[u32]) -> io::Result<Loss>;
    /// Makes `state.params`, `state.m` and `state.v` current.
    fn sync(&mut self, state: &mut TrainState) -> io::Result<()>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackboneSummary {
    pub start_step: u64,
    pub final_step: u64,
    pub parameters: usize,
    pub tokens_trained: u64,
    /// `BackboneLayout::train_flops_per_token` times the tokens trained.
    pub approx_train_flops: f64,
    pub seconds: f64,
    pub tokens_per_second: f64,
    /// Exit-weighted next-token loss (nats) of the last batch.
    pub final_train_loss: f64,
    pub final_valid: Option<LanguageMetrics>,
}

fn invalid_data(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Runs updates until `min(stop_at, cfg.steps)`, sampling windows of the
/// stream from `state.sampler` as base training does. Validation and
/// checkpoints first [`BackboneBackend::sync`] the state.
#[allow(clippy::too_many_arguments)]
pub fn train_backbone(
    cfg: &BackboneTrainConfig,
    layout: &BackboneLayout,
    stream: &TokenStream,
    valid: &TokenDocs,
    state: &mut TrainState,
    backend: &mut dyn BackboneBackend,
    stop_at: u64,
    checkpoint: Option<&Path>,
    mut on_event: impl FnMut(&Event) -> io::Result<()>,
) -> io::Result<BackboneSummary> {
    let (target, ctx) = (stop_at.min(cfg.steps), cfg.backbone.ctx);
    let span = ctx + 1;
    if stream.len() <= span {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "token stream shorter than one window"));
    }
    let tokens_per_step = (cfg.batch_sequences * ctx) as u64;
    let (start_step, started) = (state.step, Instant::now());
    let (mut window_started, mut window_tokens) = (Instant::now(), 0u64);
    let (mut last_loss, mut final_valid) = (f64::NAN, None);
    let mut windows = vec![Vec::with_capacity(span); cfg.batch_sequences];
    while state.step < target {
        for w in &mut windows {
            stream.window(state.sampler.index(stream.len() - span + 1), span, w);
        }
        let lr = cfg.lr_at(state.step);
        let (loss, grad_norm) = backend.step(&windows, state.step, lr)?;
        let loss = loss.nll / loss.count.max(1) as f64;
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Err(invalid_data("nonfinite training metric"));
        }
        state.step += 1;
        (last_loss, window_tokens) = (loss, window_tokens + tokens_per_step);
        let step = state.step;
        let due = |every: u64| (every > 0 && step.is_multiple_of(every)) || step == target;
        if due(cfg.log_every) {
            let tokens_per_second = window_tokens as f64 / window_started.elapsed().as_secs_f64().max(1e-9);
            on_event(&Event::Step(StepRecord { step, loss, lr, grad_norm, tokens_per_second, supervised_tokens: None }))?;
            (window_started, window_tokens) = (Instant::now(), 0);
        }
        if due(cfg.eval_every) {
            let metrics = backbone_language(backend, ctx, cfg.micro_batch, valid)?;
            if !metrics.bits_per_byte.is_finite() {
                return Err(invalid_data("nonfinite validation metric"));
            }
            on_event(&Event::Valid(ValidRecord { step, english_valid: metrics.clone(), general_valid: None }))?;
            final_valid = Some(metrics);
        }
        if let Some(path) = checkpoint.filter(|_| due(cfg.checkpoint_every)) {
            backend.sync(state)?;
            let sha256 = save_backbone_checkpoint(path, cfg, layout, state)?;
            on_event(&Event::Checkpoint { step, sha256 })?;
        }
    }
    backend.sync(state)?;
    let seconds = started.elapsed().as_secs_f64();
    let tokens_trained = (state.step - start_step) * tokens_per_step;
    Ok(BackboneSummary {
        start_step,
        final_step: state.step,
        parameters: layout.parameters(),
        tokens_trained,
        approx_train_flops: layout.train_flops_per_token() * tokens_trained as f64,
        seconds,
        tokens_per_second: tokens_trained as f64 / seconds.max(1e-9),
        final_train_loss: last_loss,
        final_valid,
    })
}

/// The exit-weighted next-token loss of `docs` in bits per byte: every
/// token after the first is scored once, over the half-context windows of
/// [`sliding_windows`] that every scorer of the project uses.
pub fn backbone_language(backend: &mut dyn BackboneBackend, ctx: usize, micro: usize, docs: &TokenDocs) -> io::Result<LanguageMetrics> {
    let span = ctx + 1;
    let (mut windows, mut targets) = (Vec::with_capacity(micro), Vec::with_capacity(micro * ctx));
    let (mut nats, mut scored, mut expected) = (0.0, 0, 0);
    let mut flush = |windows: &mut Vec<Vec<u32>>, targets: &mut Vec<u32>| -> io::Result<()> {
        while windows.len() < micro {
            windows.push(vec![BOS; span]);
            targets.extend(std::iter::repeat_n(IGNORE_TARGET, ctx));
        }
        let loss = backend.loss(windows, targets)?;
        (nats, scored) = (nats + loss.nll, scored + loss.count);
        windows.clear();
        targets.clear();
        Ok(())
    };
    for doc in &docs.docs {
        for w in sliding_windows(ctx, doc.len()) {
            let tokens = &doc[w.start..w.end];
            expected += tokens.len() - w.score_from;
            targets.extend((1..span).map(|i| if i >= w.score_from && i < tokens.len() { tokens[i] } else { IGNORE_TARGET }));
            let mut window = tokens.to_vec();
            window.resize(span, BOS);
            windows.push(window);
            if windows.len() == micro {
                flush(&mut windows, &mut targets)?;
            }
        }
    }
    if !windows.is_empty() {
        flush(&mut windows, &mut targets)?;
    }
    if scored != expected {
        return Err(invalid_data("the backend scored other predictions than the windows declare"));
    }
    Ok(LanguageMetrics { documents: docs.docs.len(), bytes: docs.bytes, bits_per_byte: nats / std::f64::consts::LN_2 / docs.bytes.max(1) as f64 })
}
