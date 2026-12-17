// SPDX-License-Identifier: Apache-2.0
//! The deterministic training loop and its resource measurement.

use std::fs;
use std::io::{self};
use std::path::Path;
use std::time::Instant;

use crate::evaluation::scoring::{language, ModelScorer};
use crate::model::Layout;

use super::*;

/// Runs steps until `min(stop_at, cfg.steps)`. Batches are sampled on the
/// host from `state.sampler`, so the data order is the same on every
/// backend; validation (scored on `threads` CPU threads) and checkpoints
/// first [`Stepper::sync`] the state.
#[allow(clippy::too_many_arguments)]
pub fn train(
    cfg: &TrainConfig,
    layout: &Layout,
    stream: &TokenStream,
    valid_docs: &[String],
    state: &mut TrainState,
    stepper: &mut dyn Stepper,
    threads: usize,
    stop_at: u64,
    checkpoint_path: Option<&Path>,
    mut on_event: impl FnMut(&Event) -> io::Result<()>,
) -> io::Result<TrainSummary> {
    let target = stop_at.min(cfg.steps);
    let span = cfg.model.ctx + 1;
    if stream.len() <= span {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "token stream shorter than one window"));
    }
    let total = layout.total;
    let tokens_per_step = (cfg.batch_sequences * cfg.model.ctx) as u64;
    let start_step = state.step;
    let started = Instant::now();
    let mut window_started = Instant::now();
    let mut window_tokens = 0u64;
    let mut last_loss = f64::NAN;
    let mut final_valid = None;
    let mut windows = Vec::with_capacity(cfg.batch_sequences * span);
    let mut window = Vec::with_capacity(span);

    while state.step < target {
        windows.clear();
        for _ in 0..cfg.batch_sequences {
            stream.window(state.sampler.index(stream.len() - span + 1), span, &mut window);
            windows.extend_from_slice(&window);
        }
        let lr = cfg.lr_at(state.step);
        let (nll, grad_norm) = stepper.step(&windows, state, lr)?;
        let loss = nll / tokens_per_step as f64;

        state.step += 1;
        last_loss = loss;
        window_tokens += tokens_per_step;
        let step = state.step;
        if step % cfg.log_every.max(1) == 0 || step == target {
            let secs = window_started.elapsed().as_secs_f64();
            on_event(&Event::Step(StepRecord {
                step,
                loss,
                lr,
                grad_norm,
                tokens_per_second: window_tokens as f64 / secs.max(1e-9),
            }))?;
            window_started = Instant::now();
            window_tokens = 0;
        }
        if (cfg.eval_every > 0 && step % cfg.eval_every == 0) || step == target {
            stepper.sync(state)?;
            let scorer = ModelScorer { layout, params: &state.params };
            let metrics = language(&scorer, valid_docs, threads);
            on_event(&Event::Valid(ValidRecord { step, english_valid: metrics.clone() }))?;
            final_valid = Some(metrics);
        }
        if let Some(path) = checkpoint_path {
            if (cfg.checkpoint_every > 0 && step % cfg.checkpoint_every == 0) || step == target {
                stepper.sync(state)?;
                let digest = save_checkpoint(path, cfg, layout, state)?;
                on_event(&Event::Checkpoint { step, sha256: digest })?;
            }
        }
    }
    stepper.sync(state)?;
    let seconds = started.elapsed().as_secs_f64();
    let tokens_trained = (state.step - start_step) * tokens_per_step;
    Ok(TrainSummary {
        start_step,
        final_step: state.step,
        parameters: total,
        tokens_trained,
        seconds,
        tokens_per_second: tokens_trained as f64 / seconds.max(1e-9),
        approx_train_flops: cfg.model.train_flops_per_token(layout) * tokens_trained as f64,
        threads,
        backend: stepper.backend(),
        final_train_loss: last_loss,
        final_valid,
    })
}

/// Peak resident set size of this process in bytes (Linux VmHWM).
pub fn peak_rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kib| kib * 1024)
}
