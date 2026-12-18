// SPDX-License-Identifier: Apache-2.0
use std::fs;

use super::*;
use crate::model::Layout;
use crate::training::{TrainConfig, TrainState};
use crate::model::ModelConfig;
use crate::compute::cpu::reference;
use crate::support::rng::Rng;
use crate::corpus::tokenizer::encode_document;
use crate::training::{load_checkpoint, train, Event, TokenStream};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (diff / norm.max(1e-300)).sqrt()
}

/// The tests need a CUDA device; without one they report and pass.
fn engine_or_skip(layout: &Layout, batch: usize, state: &TrainState) -> Option<GpuEngine> {
    match GpuEngine::new(layout, batch, state, 0) {
        Ok(e) => Some(e),
        Err(e) => {
            eprintln!("skipping CUDA test: {e}");
            None
        }
    }
}

#[test]
fn gradients_match_reference_and_are_deterministic() {
    let _device = device_lock();
    let cfg = ModelConfig { vocab: 257, ctx: 16, d_model: 32, n_layer: 2, n_head: 2, d_ff: 64 };
    let layout = Layout::new(cfg);
    let state = TrainState::fresh(&layout, 7);
    let batch = 4;
    let Some(mut engine) = engine_or_skip(&layout, batch, &state) else { return };
    let mut rng = Rng::new(11);
    let windows: Vec<u32> = (0..batch * (cfg.ctx + 1)).map(|_| rng.below(256) as u32).collect();
    let scale = 1.0 / (batch * cfg.ctx) as f32;
    let (cpu_nll, cpu_grad) = reference::batch_gradient(&layout, &state.params, &windows, scale);

    let gpu_nll = engine.gradients(&windows, scale).unwrap();
    let gpu_grad = engine.gradient_host().unwrap();
    assert!((gpu_nll - cpu_nll).abs() / cpu_nll < 1e-5, "nll {gpu_nll} vs {cpu_nll}");
    assert!(rel_l2(&gpu_grad, &cpu_grad) < 1e-4, "gradient relative error {}", rel_l2(&gpu_grad, &cpu_grad));
    for t in &layout.tensors {
        let r = t.offset..t.offset + t.len();
        assert!(rel_l2(&gpu_grad[r.clone()], &cpu_grad[r]) < 1e-3, "tensor {}", t.name);
    }
    engine.gradients(&windows, scale).unwrap();
    assert_eq!(engine.gradient_host().unwrap(), gpu_grad, "repeated gradients differ");
}

#[test]
fn training_learns_and_resumes_bitwise() {
    let _device = device_lock();
    let model = ModelConfig { vocab: 257, ctx: 16, d_model: 16, n_layer: 2, n_head: 2, d_ff: 32 };
    let cfg = TrainConfig {
        model,
        seed: 5,
        steps: 40,
        batch_sequences: 8,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 5,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 1,
        eval_every: 0,
        checkpoint_every: 0,
    };
    let layout = Layout::new(model);
    let docs: Vec<Vec<u32>> = (0..200).map(|i| encode_document(&format!("the cat {} sleeps. the dogs sleep.", i % 7))).collect();
    let stream = TokenStream::pack(docs, 5);
    let valid = vec!["the cat 3 sleeps.".to_owned()];
    let run = |state: &mut TrainState, stop_at: u64, ckpt: Option<&std::path::Path>| {
        let mut stepper = GpuStepper::new(&cfg, &layout, state, 0).unwrap();
        let mut first = None;
        let summary = train(&cfg, &layout, &stream, &valid, state, &mut stepper, 2, stop_at, ckpt, |e| {
            if let Event::Step(s) = e {
                first.get_or_insert(s.loss);
            }
            Ok(())
        })
        .unwrap();
        (summary, first)
    };
    let fresh = TrainState::fresh(&layout, cfg.seed);
    if engine_or_skip(&layout, cfg.batch_sequences, &fresh).is_none() {
        return;
    }
    let mut full = fresh.clone();
    let (summary, first) = run(&mut full, u64::MAX, None);
    assert!(summary.final_train_loss < first.unwrap() * 0.75, "{} vs {:?}", summary.final_train_loss, first);
    assert_eq!(summary.backend, "cuda:0");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ckpt.safetensors");
    let mut part = fresh;
    run(&mut part, 17, Some(&path));
    let mut loaded = load_checkpoint(&fs::read(&path).unwrap()).unwrap();
    assert_eq!((loaded.state.step, &loaded.state.params, loaded.config), (17, &part.params, cfg));
    run(&mut loaded.state, u64::MAX, None);
    assert_eq!(loaded.state.params, full.params, "resume is bitwise identical");
}

// BF16 tensor-core products (matmul.rs).

use super::matmul::{bf16_round, measure, Format, Shape};

#[test]
fn host_rounding_is_round_to_nearest_even() {
    assert_eq!(bf16_round(1.0), 1.0);
    // 1 + 2^-8 lies exactly between 1 and 1 + 2^-7: ties go to even (1.0).
    assert_eq!(bf16_round(1.0 + 2f32.powi(-8)), 1.0);
    assert_eq!(bf16_round(1.0 + 3.0 * 2f32.powi(-8)), 1.0 + 2.0 * 2f32.powi(-7));
    assert!(bf16_round(f32::NAN).is_nan());
    assert_eq!(bf16_round(f32::INFINITY), f32::INFINITY);
    assert_eq!(bf16_round(-2.5), -2.5);
}

#[test]
fn gpu_bf16_products_track_fp64_within_bf16_rounding() {
    let _device = device_lock();
    let shapes = [Shape { name: "test", m: 96, n: 80, k: 256, batch: 3 }];
    let Ok(results) = measure(0, &shapes, 1, 256, 7) else {
        eprintln!("skipping: no usable CUDA device");
        return;
    };
    let fp32 = results.iter().find(|r| r.format == Format::Fp32).unwrap();
    let bf16 = results.iter().find(|r| r.format == Format::Bf16).unwrap();
    assert!(fp32.relative_l2_error_vs_f64 < 1e-6, "{fp32:?}");
    // Rounding both inputs to 8 significant bits gives a relative error
    // of order 2^-8 per product; sums of random-sign terms stay near it.
    assert!(bf16.relative_l2_error_vs_f64 < 1e-2, "{bf16:?}");
    assert!(bf16.relative_l2_error_vs_f64 > fp32.relative_l2_error_vs_f64);
}
