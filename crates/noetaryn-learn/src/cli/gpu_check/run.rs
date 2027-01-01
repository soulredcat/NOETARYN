// SPDX-License-Identifier: Apache-2.0
//! `gpu-check`: the mixed-precision engine against the CPU oracle
//! (gradient, trajectory, determinism), GPU evaluation against the CPU
//! scorer, and training throughput and memory.

use std::io;
use std::time::Instant;

use noetaryn_learn::compute::cpu::reference::{self, ReferenceStepper};
use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::support::worst::max_error;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::compute::cuda::mixed::{MixedEngine, MixedStepper};
use noetaryn_learn::corpus::tokenizer::BOS;
use noetaryn_learn::evaluation::scoring::{ModelScorer, Scorer, TokenDocs};
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::training::{Stepper, TrainConfig, TrainState};

use super::inputs::{config, targets, tokens, CheckMode};
use serde_json::{json, Value};

/// Tokens generated per prompt in the greedy comparison.
const GENERATED: usize = 24;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (diff / norm.max(1e-300)).sqrt()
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
    let worst = max_error(want.iter().zip(&got).map(|(w, g)| (w.0 - g.0).abs() / w.0.abs().max(1e-30)));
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
pub(crate) fn run(model: ModelConfig, seed: u64, (batch, steps): (usize, u64), bench_batches: &[usize], bench_steps: u64, device: usize, mode: CheckMode) -> io::Result<Value> {
    if model.ctx < 33 || model.vocab <= BOS as usize || batch == 0 || steps == 0 || bench_steps == 0 || bench_batches.contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "GPU checks need context at least 33, a vocabulary containing BOS, and positive batch and step counts"));
    }
    let span = model.ctx + 1;
    let positions = |b: usize| (b * model.ctx) as u64;

    // 1. One batch gradient against the oracle, and GPU repeatability.
    let cfg = config(model, seed, batch, steps, mode);
    cfg.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let layout = Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, seed);
    let mut data = Rng::stream(seed, "gpu-check-data");
    let batch0 = tokens(&mut data, batch * span, model.vocab);
    let target = targets(&batch0, model.ctx, model.ctx / 2, mode);
    let input = target.batch(&batch0);
    let scale = 1.0 / target.scored as f32;
    let (ref_nll, ref_grad) = reference::batch_gradient_input(&layout, &fresh.params, input, scale);
    let mut engine = MixedEngine::build_with_slots(&layout, (batch, None), &fresh, device, mode.packed)?;
    let gpu_nll = engine.gradients_batch(input, scale)?;
    let gpu_grad = engine.gradient_host()?;
    engine.gradients_batch(input, scale)?;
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
            let target = targets(w, model.ctx, model.ctx / 2 + state.step as usize, mode);
            let (nll, _) = stepper.step_batch(target.batch(w), &mut state, lr)?;
            losses.push(nll / target.scored as f64);
            state.step += 1;
        }
        stepper.sync(&mut state)?;
        Ok((state, losses))
    };
    let (ref_state, ref_losses) = trajectory(&mut ReferenceStepper::new(&cfg, &layout))?;
    let (gpu_state, gpu_losses) = trajectory(&mut MixedStepper::new(&cfg, &layout, &fresh, device)?)?;
    let max_loss_diff = max_error(ref_losses.iter().zip(&gpu_losses).map(|(a, b)| (a - b).abs()));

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
            let cfg_candidate = TrainConfig { micro_batch: micro, ..config(model, seed, b, bench_steps + 3, mode) };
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
            Ok(micro) => TrainConfig { micro_batch: Some(micro), ..config(model, seed, b, bench_steps + 3, mode) },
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
            let target = targets(&batch_windows, model.ctx, model.ctx / 2 + i as usize, mode);
            stepper.step_batch(target.batch(&batch_windows), &mut state, lr)?;
            state.step += 1;
            if i >= 3 {
                supervised += target.scored as u64;
                timed += started.elapsed().as_secs_f64();
            }
        }
        let per_step = timed / bench_steps as f64;
        let docs = TokenDocs { docs: [model.ctx, model.ctx + 1].into_iter().map(|len|
            std::iter::once(BOS).chain(tokens(&mut data, len - 1, model.vocab)).collect()).collect(), bytes: 2 * model.ctx as u64 - 1 };
        let validation_check = stepper.language(&layout, &state, &docs, 1, false)?;
        if !validation_check.bits_per_byte.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite joint validation in GPU check"));
        }
        let mut entry = json!({
            "batch": b,
            "micro_batch": stepper.engine().micro_batch(),
            "tokens_per_second": positions(b) as f64 / per_step,
            "seconds_per_step": per_step,
            "model_tflops_per_second": step_flops(&layout, b) / per_step / 1e12,
            "engine_bytes": memory.engine_bytes,
            "device_free_bytes_after_alloc": memory.device_free_bytes,
            "device_free_bytes_after_validation_alloc": validation_memory.device_free_bytes,
            "device_free_bytes_after_graph_and_validation": stepper.engine().memory()?.device_free_bytes,
            "joint_validation_bits_per_byte": validation_check.bits_per_byte,
        });
        if mode.masked || mode.packed {
            entry["supervised_tokens_per_second"] = json!(supervised as f64 / timed);
        }
        bench.push(entry);
    }

    Ok(json!({
        "format": "noetaryn.gpu-check",
        "format_version": if mode.packed { 6 } else if mode.masked { 5 } else { 4 },
        "validation_sequences": mode.validation_sequences,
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
