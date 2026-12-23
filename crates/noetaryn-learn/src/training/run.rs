// SPDX-License-Identifier: Apache-2.0
//! The deterministic training loop and its resource measurement.

use std::fs;
use std::io::{self};
use std::path::Path;
use std::time::Instant;

use crate::evaluation::scoring::TokenDocs;
use crate::model::{Layout, Slot};
use noetaryn_tokenizer::bpe::BOS;

use super::*;

/// The general language a tuning run replays: the whole training stream of
/// its token manifest and that manifest's validation documents.
#[derive(Debug, Clone, Copy)]
pub struct Replay<'a> {
    pub stream: &'a TokenStream,
    pub valid: &'a TokenDocs,
}

/// Runs steps until `min(stop_at, cfg.steps)`. Batches are sampled on the
/// host from `state.sampler`, so the data order is the same on every
/// backend; validation (scored on `threads` CPU threads) and checkpoints
/// first [`Stepper::sync`] the state. `replay` is given exactly when the
/// configuration replays general language.
#[allow(clippy::too_many_arguments)]
pub fn train(
    cfg: &TrainConfig,
    layout: &Layout,
    stream: &TokenStream,
    valid_docs: &TokenDocs,
    replay: Option<Replay<'_>>,
    state: &mut TrainState,
    stepper: &mut dyn Stepper,
    threads: usize,
    stop_at: u64,
    checkpoint_path: Option<&Path>,
    mut on_event: impl FnMut(&Event) -> io::Result<()>,
) -> io::Result<TrainSummary> {
    let target = stop_at.min(cfg.steps);
    let span = cfg.model.ctx + 1;
    let assistant_only = cfg.dialogue_base.is_some();
    let mut dialogue = if assistant_only {
        let windows = stream.dialogue_windows(cfg.model.ctx)?;
        if windows.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "no assistant answer windows"));
        }
        Some(windows)
    } else {
        if stream.len() <= span {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "token stream shorter than one window"));
        }
        None
    };
    let packed = match cfg.dialogue_packing {
        Some(DialoguePacking::BestFitV1) => Some(PackedDialogue::new(dialogue.take().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "packing requires assistant windows"))?, cfg.model.ctx)?),
        None => None,
    };
    let replay = match (replay, cfg.replay_per_million) {
        (Some(r), Some(rate)) if r.stream.len() > span && !r.valid.docs.is_empty() => Some((r, rate as usize)),
        (None, None) => None,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "replay needs its stream and validation documents exactly when configured")),
    };
    let total = layout.total;
    let tokens_per_step = (cfg.batch_sequences * cfg.model.ctx) as u64;
    let start_step = state.step;
    let started = Instant::now();
    let mut window_started = Instant::now();
    let mut window_tokens = 0u64;
    let mut last_loss = f64::NAN;
    let mut final_valid = None;
    let mut final_general_valid = None;
    let mut windows = Vec::with_capacity(cfg.batch_sequences * span);
    let mut window = Vec::with_capacity(span);
    let mut targets = Vec::new();
    let mut slots = Vec::new();
    let mut supervised = 0u64;

    while state.step < target {
        windows.clear();
        targets.clear();
        slots.clear();
        for _ in 0..cfg.batch_sequences {
            if let (Some((r, rate)), Some(_)) = (&replay, &packed) {
                if state.sampler.index(1_000_000) < *rate {
                    r.stream.window(state.sampler.index(r.stream.len() - span + 1), span, &mut window);
                    windows.extend_from_slice(&window);
                    targets.extend_from_slice(&window[1..]);
                    slots.extend((0..cfg.model.ctx).map(|at| Slot { pos: at as u32, hole: [0, 0] }));
                    continue;
                }
            }
            if let Some(packed) = &packed {
                let index = state.sampler.index(packed.pack_count());
                packed.append(index, stream, &mut windows, &mut targets, &mut slots, &mut window)?;
                continue;
            }
            if let Some(choices) = &dialogue {
                let w = choices[state.sampler.index(choices.len())];
                stream.window(w.start, w.end - w.start, &mut window);
                targets.extend(std::iter::repeat_n(IGNORE_TARGET, w.score_from - 1));
                targets.extend_from_slice(&window[w.score_from..]);
                targets.extend(std::iter::repeat_n(IGNORE_TARGET, span - window.len()));
                window.resize(span, BOS);
            } else {
                stream.window(state.sampler.index(stream.len() - span + 1), span, &mut window);
            }
            windows.extend_from_slice(&window);
        }
        let lr = cfg.lr_at(state.step);
        let mask = assistant_only.then_some(targets.as_slice());
        let batch = StepBatch { windows: &windows, targets: mask, slots: packed.as_ref().map(|_| slots.as_slice()) };
        let (nll, grad_norm) = stepper.step_batch(batch, state, lr)?;
        let scored = target_count(&windows, mask, cfg.model.ctx)? as u64;
        supervised += scored;
        let loss = nll / scored as f64;
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite training metric"));
        }

        state.step += 1;
        last_loss = loss;
        window_tokens += tokens_per_step;
        let step = state.step;
        if step.is_multiple_of(cfg.log_every.max(1)) || step == target {
            let secs = window_started.elapsed().as_secs_f64();
            on_event(&Event::Step(StepRecord {
                step,
                loss,
                lr,
                grad_norm,
                tokens_per_second: window_tokens as f64 / secs.max(1e-9),
                supervised_tokens: assistant_only.then_some(scored),
            }))?;
            window_started = Instant::now();
            window_tokens = 0;
        }
        if (cfg.eval_every > 0 && step.is_multiple_of(cfg.eval_every)) || step == target {
            stepper.sync(state)?;
            let metrics = stepper.language(layout, state, valid_docs, threads, assistant_only)?;
            if !metrics.bits_per_byte.is_finite() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite validation metric"));
            }
            let general = replay.map(|(r, _)| stepper.language(layout, state, r.valid, threads, false)).transpose()?;
            if general.as_ref().is_some_and(|g| !g.bits_per_byte.is_finite()) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite validation metric"));
            }
            on_event(&Event::Valid(ValidRecord { step, english_valid: metrics.clone(), general_valid: general.clone() }))?;
            final_valid = Some(metrics);
            final_general_valid = general;
        }
        if let Some(path) = checkpoint_path {
            if (cfg.checkpoint_every > 0 && step.is_multiple_of(cfg.checkpoint_every)) || step == target {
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
        supervised_tokens: assistant_only.then_some(supervised),
        seconds,
        tokens_per_second: tokens_trained as f64 / seconds.max(1e-9),
        approx_train_flops: cfg.model.train_flops_per_token(layout) * tokens_trained as f64,
        threads,
        backend: stepper.backend(),
        final_train_loss: last_loss,
        final_valid,
        final_general_valid,
    })
}

/// Peak resident set size of this process in bytes (Linux VmHWM).
pub fn peak_rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kib| kib * 1024)
}
