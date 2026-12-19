// SPDX-License-Identifier: Apache-2.0
//! `gpu-check`: the mixed-precision engine against the CPU oracle
//! (gradient, trajectory, determinism), GPU evaluation against the CPU
//! scorer, and training throughput and memory.

use std::io;
use std::time::Instant;

use noetaryn_learn::compute::cpu::reference::{self, ReferenceStepper};
use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::compute::cuda::mixed::{MixedEngine, MixedStepper};
use noetaryn_learn::corpus::tokenizer::BOS;
use noetaryn_learn::evaluation::scoring::{ModelScorer, Scorer};
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::training::{Stepper, TrainConfig, TrainState, IGNORE_TARGET};
use serde_json::{json, Value};

/// Tokens generated per prompt in the greedy comparison.
const GENERATED: usize = 24;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (diff / norm.max(1e-300)).sqrt()
}

fn config(model: ModelConfig, seed: u64, batch: usize, steps: u64) -> TrainConfig {
    TrainConfig {
        model,
        seed,
        steps,
        batch_sequences: batch,
        lr: 1e-3,
        min_lr: 1e-4,
        warmup_steps: steps.div_ceil(4),
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 1,
        eval_every: 0,
        checkpoint_every: 0,
        tokenizer: None,
        micro_batch: None,
        validation_sequences: None,
        corpus: None,
        dialogue_base: None,
    }
}

/// Tokens below the last vocabulary entry from a seeded generator: the
/// comparison needs identical inputs on both sides, not natural text.
fn tokens(rng: &mut Rng, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.below(vocab as u64 - 1) as u32).collect()
}

/// Generated next-token masks with a different context-only prefix in each
/// window and step. Every window has at least one supervised target.
fn targets(windows: &[u32], ctx: usize, phase: usize, enabled: bool) -> (Option<Vec<u32>>, usize) {
    let count = windows.len() / (ctx + 1) * ctx;
    if !enabled {
        return (None, count);
    }
    let mut masked = Vec::with_capacity(count);
    let mut scored = 0;
    for (i, w) in windows.chunks(ctx + 1).enumerate() {
        let prefix = (phase + i) % ctx;
        masked.extend(std::iter::repeat_n(IGNORE_TARGET, prefix));
        masked.extend_from_slice(&w[prefix + 1..]);
        scored += ctx - prefix;
    }
    (Some(masked), scored)
}

/// Model FLOPs of one training step: six per parameter and token, plus the
/// attention scores and their weighted sums.
fn step_flops(layout: &Layout, batch: usize) -> f64 {
    let c = layout.config;
    let positions = (batch * c.ctx) as f64;
    6.0 * layout.total as f64 * positions + 12.0 * (c.n_layer * c.d_model * c.ctx) as f64 * positions
}

/// Per-document bits and greedy outputs of the device against the CPU
/// scorer, for the given weights.
fn evaluation(layout: &Layout, params: &[f32], rng: &mut Rng, device: usize) -> io::Result<Value> {
    let (ctx, vocab) = (layout.config.ctx, layout.config.vocab);
    let doc = |rng: &mut Rng, n: usize| std::iter::once(BOS).chain(tokens(rng, n - 1, vocab)).collect::<Vec<u32>>();
    let lengths = [1, 2, 17, ctx - 1, ctx, ctx + 1, ctx + 2, 2 * ctx, 3 * ctx + 7];
    let docs: Vec<Vec<u32>> = lengths.iter().chain(&lengths).map(|&n| doc(rng, n)).collect();
    let prompts: Vec<Vec<u32>> = [1, 2, 5, 9, 33, ctx - GENERATED, ctx - 5, ctx - 1, ctx].iter().map(|&n| doc(rng, n)).collect();
    let mut cpu = ModelScorer { layout, params };
    let mut gpu = InferEngine::new(layout, params, device, EVALUATION_SHARE)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (want, got) = (cpu.doc_bits(&docs, threads)?, gpu.doc_bits(&docs, 1)?);
    let worst = want.iter().zip(&got).map(|(w, g)| (w.0 - g.0).abs() / w.0.abs().max(1e-30)).fold(0f64, f64::max);
    let (want, got) = (cpu.greedy(&prompts, GENERATED, threads)?, gpu.greedy(&prompts, GENERATED, 1)?);
    Ok(json!({
        "documents": docs.len(),
        "worst_relative_bits_difference": worst,
        "prompts": prompts.len(),
        "greedy_identical": want.iter().zip(&got).filter(|(w, g)| w == g).count(),
    }))
}

/// The checks and measurements of `model`. The CPU oracle sides cost the
/// model's FLOPs on the host: large shapes take a small `batch` and few `steps`.
pub fn run(model: ModelConfig, seed: u64, (batch, steps): (usize, u64), bench_batches: &[usize], bench_steps: u64, device: usize, masked_targets: bool) -> io::Result<Value> {
    let span = model.ctx + 1;
    let positions = |b: usize| (b * model.ctx) as u64;

    // 1. One batch gradient against the oracle, and GPU repeatability.
    let cfg = config(model, seed, batch, steps);
    let layout = Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, seed);
    let mut data = Rng::stream(seed, "gpu-check-data");
    let batch0 = tokens(&mut data, batch * span, model.vocab);
    let (mask, scored) = targets(&batch0, model.ctx, model.ctx / 2, masked_targets);
    let scale = 1.0 / scored as f32;
    let (ref_nll, ref_grad) = match &mask {
        Some(mask) => reference::batch_gradient_targets(&layout, &fresh.params, &batch0, Some(mask), scale),
        None => reference::batch_gradient(&layout, &fresh.params, &batch0, scale),
    };
    let mut engine = MixedEngine::new(&layout, batch, &fresh, device)?;
    let mut gradient = || match &mask {
        Some(mask) => engine.gradients_targets(&batch0, Some(mask), scale),
        None => engine.gradients(&batch0, scale),
    };
    let gpu_nll = gradient()?;
    let gpu_grad = engine.gradient_host()?;
    match &mask {
        Some(mask) => engine.gradients_targets(&batch0, Some(mask), scale)?,
        None => engine.gradients(&batch0, scale)?,
    };
    let repeat_identical = engine.gradient_host()? == gpu_grad;
    let micro_batch = engine.micro_batch();
    drop(engine);
    let worst = layout
        .tensors
        .iter()
        .map(|t| (t.name.clone(), rel_l2(&gpu_grad[t.offset..t.offset + t.len()], &ref_grad[t.offset..t.offset + t.len()])))
        .fold((String::new(), 0f64), |a, b| if b.1 > a.1 { b } else { a });

    // 2. A short trajectory (gradients and AdamW) from the same state and data.
    let batches: Vec<Vec<u32>> = (0..steps).map(|_| tokens(&mut data, batch * span, model.vocab)).collect();
    let trajectory = |stepper: &mut dyn Stepper| -> io::Result<(TrainState, Vec<f64>)> {
        let mut state = fresh.clone();
        let mut losses = Vec::new();
        for w in &batches {
            let lr = cfg.lr_at(state.step);
            let (mask, scored) = targets(w, model.ctx, model.ctx / 2 + state.step as usize, masked_targets);
            let (nll, _) = stepper.step_targets(w, mask.as_deref(), &mut state, lr)?;
            losses.push(nll / scored as f64);
            state.step += 1;
        }
        stepper.sync(&mut state)?;
        Ok((state, losses))
    };
    let (ref_state, ref_losses) = trajectory(&mut ReferenceStepper::new(&cfg, &layout))?;
    let (gpu_state, gpu_losses) = trajectory(&mut MixedStepper::new(&cfg, &layout, &fresh, device)?)?;
    let max_loss_diff = ref_losses.iter().zip(&gpu_losses).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);

    // 3. Evaluation of the trained weights on the device against the CPU scorer.
    let evaluation = evaluation(&layout, &gpu_state.params, &mut data, device)?;

    // 4. Throughput and memory over increasing batch sizes, each with the
    // largest micro-batch that fits: the planned one, else the largest
    // smaller divisor of the batch that holds both training and validation.
    let mut bench = Vec::new();
    for &b in bench_batches {
        let mut state = TrainState::fresh(&layout, seed);
        let candidates = std::iter::once(None).chain((1..b).rev().filter(|d| b.is_multiple_of(*d)).map(Some));
        let mut fitted = Err(String::new());
        for micro in candidates {
            let cfg_candidate = TrainConfig { micro_batch: micro, ..config(model, seed, b, bench_steps + 3) };
            let fit = MixedStepper::new(&cfg_candidate, &layout, &state, device).and_then(|mut stepper| {
                stepper.prepare_validation()?;
                Ok(stepper.engine().micro_batch())
            });
            match fit {
                Ok(micro) => {
                    fitted = Ok(micro);
                    break;
                }
                Err(e) => fitted = Err(e.to_string()),
            }
        }
        let cfg_b = match fitted {
            Ok(micro) => TrainConfig { micro_batch: Some(micro), ..config(model, seed, b, bench_steps + 3) },
            Err(e) => {
                bench.push(json!({"batch": b, "error": e}));
                break;
            }
        };
        let mut stepper = MixedStepper::new(&cfg_b, &layout, &state, device)?;
        let memory = stepper.engine().memory()?;
        stepper.prepare_validation()?;
        let validation_memory = stepper.engine().memory()?;
        let batch_windows = tokens(&mut data, b * span, model.vocab);
        let mut timed = 0f64;
        let mut supervised = 0u64;
        for i in 0..bench_steps + 3 {
            let started = Instant::now();
            let lr = cfg_b.lr_at(state.step);
            let (mask, scored) = targets(&batch_windows, model.ctx, model.ctx / 2 + i as usize, masked_targets);
            stepper.step_targets(&batch_windows, mask.as_deref(), &mut state, lr)?;
            state.step += 1;
            if i >= 3 {
                supervised += scored as u64;
                timed += started.elapsed().as_secs_f64();
            }
        }
        let per_step = timed / bench_steps as f64;
        let mut entry = json!({
            "batch": b,
            "micro_batch": stepper.engine().micro_batch(),
            "tokens_per_second": positions(b) as f64 / per_step,
            "seconds_per_step": per_step,
            "model_tflops_per_second": step_flops(&layout, b) / per_step / 1e12,
            "engine_bytes": memory.engine_bytes,
            "device_free_bytes_after_alloc": memory.device_free_bytes,
            "device_free_bytes_after_validation_alloc": validation_memory.device_free_bytes,
        });
        if masked_targets {
            entry["supervised_tokens_per_second"] = json!(supervised as f64 / timed);
        }
        bench.push(entry);
    }

    Ok(json!({
        "format": "noetaryn.gpu-check",
        "format_version": if masked_targets { 5 } else { 4 },
        "model": cfg.model,
        "parameters": layout.total,
        "cublaslt_version": blas::version(),
        "gradient": {
            "batch": batch,
            "micro_batch": micro_batch,
            "nll_relative_difference": (gpu_nll - ref_nll).abs() / ref_nll,
            "relative_l2_error": rel_l2(&gpu_grad, &ref_grad),
            "worst_tensor": worst.0,
            "worst_tensor_relative_l2_error": worst.1,
            "repeat_bitwise_identical": repeat_identical,
        },
        "trajectory": {
            "steps": steps,
            "batch": batch,
            "final_loss_reference": ref_losses.last(),
            "final_loss_gpu": gpu_losses.last(),
            "max_abs_loss_difference": max_loss_diff,
            "final_params_relative_l2_difference": rel_l2(&gpu_state.params, &ref_state.params),
        },
        "evaluation": evaluation,
        "throughput": bench,
    }))
}
