// SPDX-License-Identifier: Apache-2.0
//! `gpu-check`: the CUDA engine against the CPU oracle (gradient,
//! trajectory, determinism), throughput and memory, and FP32 against BF16
//! tensor-core products.

use std::io;
use std::time::Instant;

use noetaryn_learn::compute::cuda::{GpuEngine, GpuStepper};
use noetaryn_learn::compute::cuda::matmul;
use noetaryn_learn::model::Layout;
use noetaryn_learn::compute::cpu::reference::{self, ReferenceStepper};
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::training::{Stepper, TrainConfig, TrainState};
use serde_json::{json, Value};

use super::common::DEFAULT_MODEL;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (diff / norm.max(1e-300)).sqrt()
}

fn config(seed: u64, batch: usize, steps: u64) -> TrainConfig {
    TrainConfig {
        model: DEFAULT_MODEL,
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
    }
}

/// Byte-valued windows from a seeded generator: the comparison needs
/// identical inputs on both sides, not natural text.
fn windows(rng: &mut Rng, batch: usize, span: usize) -> Vec<u32> {
    (0..batch * span).map(|_| rng.below(256) as u32).collect()
}

pub fn run(seed: u64, batch: usize, steps: u64, bench_batches: &[usize], bench_steps: u64, matmul_repeats: usize, device: usize) -> io::Result<Value> {
    let span = DEFAULT_MODEL.ctx + 1;
    let tokens = |b: usize| (b * DEFAULT_MODEL.ctx) as u64;

    // 1. One batch gradient against the oracle, and GPU repeatability.
    let cfg = config(seed, batch, steps);
    let layout = Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, seed);
    let mut data = Rng::stream(seed, "gpu-check-data");
    let batch0 = windows(&mut data, batch, span);
    let scale = 1.0 / tokens(batch) as f32;
    let (ref_nll, ref_grad) = reference::batch_gradient(&layout, &fresh.params, &batch0, scale);
    let mut engine = GpuEngine::new(&layout, batch, &fresh, device)?;
    let gpu_nll = engine.gradients(&batch0, scale)?;
    let gpu_grad = engine.gradient_host()?;
    engine.gradients(&batch0, scale)?;
    let repeat_identical = engine.gradient_host()? == gpu_grad;
    let worst = layout
        .tensors
        .iter()
        .map(|t| (t.name.clone(), rel_l2(&gpu_grad[t.offset..t.offset + t.len()], &ref_grad[t.offset..t.offset + t.len()])))
        .fold((String::new(), 0f64), |a, b| if b.1 > a.1 { b } else { a });
    let cublas_version = engine.cublas_version()?;
    drop(engine);

    // 2. A short trajectory (gradients and AdamW) from the same state and data.
    let batches: Vec<Vec<u32>> = (0..steps).map(|_| windows(&mut data, batch, span)).collect();
    let trajectory = |stepper: &mut dyn Stepper| -> io::Result<(TrainState, Vec<f64>)> {
        let mut state = fresh.clone();
        let mut losses = Vec::new();
        for w in &batches {
            let lr = cfg.lr_at(state.step);
            let (nll, _) = stepper.step(w, &mut state, lr)?;
            losses.push(nll / tokens(batch) as f64);
            state.step += 1;
        }
        stepper.sync(&mut state)?;
        Ok((state, losses))
    };
    let (ref_state, ref_losses) = trajectory(&mut ReferenceStepper::new(&cfg, &layout))?;
    let (gpu_state, gpu_losses) = trajectory(&mut GpuStepper::new(&cfg, &layout, &fresh, device)?)?;
    let max_loss_diff = ref_losses.iter().zip(&gpu_losses).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);

    // 3. Throughput and memory over increasing batch sizes.
    let mut bench = Vec::new();
    for &b in bench_batches {
        let cfg_b = config(seed, b, bench_steps + 3);
        let mut state = TrainState::fresh(&layout, seed);
        let mut stepper = match GpuStepper::new(&cfg_b, &layout, &state, device) {
            Ok(s) => s,
            Err(e) => {
                bench.push(json!({"batch": b, "error": e.to_string()}));
                break;
            }
        };
        let memory = stepper.engine().memory()?;
        let batch_windows = windows(&mut data, b, span);
        let mut timed = 0f64;
        for i in 0..bench_steps + 3 {
            let started = Instant::now();
            let lr = cfg_b.lr_at(state.step);
            stepper.step(&batch_windows, &mut state, lr)?;
            state.step += 1;
            if i >= 3 {
                timed += started.elapsed().as_secs_f64();
            }
        }
        bench.push(json!({
            "batch": b,
            "tokens_per_second": (tokens(b) * bench_steps) as f64 / timed,
            "seconds_per_step": timed / bench_steps as f64,
            "engine_bytes": memory.engine_bytes,
            "device_free_bytes_after_alloc": memory.device_free_bytes,
        }));
    }

    // 4. FP32 SGEMM against BF16 tensor-core products (FP32 accumulation)
    // on the matrix shapes of the planned B1 base model.
    let matmul = matmul::measure(device, &matmul::B1_SHAPES, matmul_repeats, 4096, seed)?;

    Ok(json!({
        "format": "noetaryn.gpu-check",
        "format_version": 3,
        "model": cfg.model,
        "parameters": layout.total,
        "cublas_version": cublas_version,
        "gradient": {
            "batch": batch,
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
        "throughput": bench,
        "matmul": matmul,
    }))
}
