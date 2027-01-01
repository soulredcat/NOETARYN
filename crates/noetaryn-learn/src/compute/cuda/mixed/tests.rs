// SPDX-License-Identifier: Apache-2.0
//! The mixed-precision step against the CPU oracle: gradients, a training
//! trajectory, bitwise repeatability and checkpoint resume.

use std::fs;

use super::*;
use crate::compute::cpu::reference::{self, ReferenceStepper};
use crate::support::worst::max_error;
use crate::evaluation::scoring::{language, ModelScorer, TokenDocs};
use crate::corpus::tokenizer::encode_document;
use crate::model::{Layout, ModelConfig, Steps};
use crate::corpus::synth::{chain_trace, chain_with, Example};
use crate::support::rng::Rng;
use crate::training::{load_checkpoint, train, Event, Stepper, TokenStream, TrainConfig, TrainState};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (diff / norm.max(1e-300)).sqrt()
}

/// The tests need a CUDA device with BF16 tensor cores; without one they report and pass.
fn engine_or_skip(layout: &Layout, batch: usize, state: &TrainState) -> Option<MixedEngine> {
    match MixedEngine::new(layout, batch, state, 0) {
        Ok(e) => Some(e),
        Err(e) => {
            eprintln!("SKIPPED: {e}");
            None
        }
    }
}

/// Two layers, head dimension 32, a context that leaves a partial attention
/// tile and a vocabulary that needs padding.
const MODEL: ModelConfig = ModelConfig { vocab: 257, ctx: 80, d_model: 64, n_layer: 2, n_head: 2, d_ff: 128, steps: Steps::Shared };

/// One batch of windows, random tokens or, with isolated trace steps, chain
/// documents with lookup traces: the device gradient against the CPU oracle.
fn gradients_match_the_oracle(model: ModelConfig, batch: usize, seed: u64) {
    let _device = device_lock();
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, seed);
    let Some(mut engine) = engine_or_skip(&layout, batch, &state) else { return };
    let mut rng = Rng::new(seed + 4);
    let windows: Vec<u32> = if model.steps.is_shared() {
        (0..batch * (model.ctx + 1)).map(|_| rng.below(model.vocab as u64 - 1) as u32).collect()
    } else {
        let docs: Vec<Example> = (0..40).filter_map(|i| chain_with(&mut rng, 1 + i % 6, &[1])).collect();
        docs.iter().flat_map(|e| encode_document(&format!("{}{}", e.prompt, chain_trace(&e.prompt).unwrap()))).cycle().take(batch * (model.ctx + 1)).collect()
    };
    let scale = 1.0 / (batch * model.ctx) as f32;
    let (cpu_nll, cpu_grad) = reference::batch_gradient(&layout, &state.params, &windows, scale);
    let nll = engine.gradients(&windows, scale).unwrap();
    let grad = engine.gradient_host().unwrap();
    let total = rel_l2(&grad, &cpu_grad);
    eprintln!("nll {nll} vs {cpu_nll}; gradient relative L2 {total:.3e}");
    for t in &layout.tensors {
        let r = t.offset..t.offset + t.len();
        eprintln!("  {:>12} {:.3e}", t.name, rel_l2(&grad[r.clone()], &cpu_grad[r]));
    }
    // BF16 operands carry 8 significant bits (relative rounding 2^-9).
    assert!((nll - cpu_nll).abs() / cpu_nll < 1e-4, "nll {nll} vs {cpu_nll}");
    assert!(total < 1e-2, "gradient relative L2 error {total}");
    for t in &layout.tensors {
        let r = t.offset..t.offset + t.len();
        let e = rel_l2(&grad[r.clone()], &cpu_grad[r]);
        assert!(e < 2e-2, "tensor {}: relative L2 error {e}", t.name);
    }
    engine.gradients(&windows, scale).unwrap();
    assert!(engine.gradient_host().unwrap() == grad, "repeated gradients differ");
}

#[test]
fn gradients_match_the_oracle_within_bf16_rounding() {
    gradients_match_the_oracle(MODEL, 3, 7);
}

#[test]
fn isolated_trace_steps_match_the_oracle() {
    gradients_match_the_oracle(ModelConfig { steps: Steps::Isolated, ..MODEL }, 3, 8);
}

/// The B1 shape: the vocabulary of tokenizer v2 and a context of 1,024.
#[test]
fn b1_shape_gradients_match_the_oracle() {
    gradients_match_the_oracle(ModelConfig { vocab: 32_768, ctx: 1024, d_model: 64, n_layer: 1, n_head: 1, d_ff: 128, steps: Steps::Shared }, 2, 17);
}

#[test]
fn micro_batches_accumulate_the_whole_batch_gradient() {
    let _device = device_lock();
    let layout = Layout::new(MODEL);
    let state = TrainState::fresh(&layout, 3);
    let batch = 4;
    let Ok(mut whole) = MixedEngine::build(&layout, (batch, Some(batch)), &state, 0) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let mut split = MixedEngine::build(&layout, (batch, Some(2)), &state, 0).unwrap();
    assert!(MixedEngine::build(&layout, (batch, Some(3)), &state, 0).is_err());
    let mut rng = Rng::new(13);
    let windows: Vec<u32> = (0..batch * (MODEL.ctx + 1)).map(|_| rng.below(256) as u32).collect();
    let scale = 1.0 / (batch * MODEL.ctx) as f32;
    let (nll_whole, nll_split) = (whole.gradients(&windows, scale).unwrap(), split.gradients(&windows, scale).unwrap());
    let (g_whole, g_split) = (whole.gradient_host().unwrap(), split.gradient_host().unwrap());
    // Same products and kernels; only the order of the batch sums differs.
    assert!((nll_whole - nll_split).abs() / nll_whole < 1e-6, "nll {nll_whole} vs {nll_split}");
    let e = rel_l2(&g_split, &g_whole);
    eprintln!("micro-batches of 2 vs whole batch: gradient relative L2 {e:.3e}");
    assert!(e < 1e-4, "split gradient differs by {e}");
    let (_, cpu) = reference::batch_gradient(&layout, &state.params, &windows, scale);
    assert!(rel_l2(&g_split, &cpu) < 1e-2);
}

fn config(steps: u64) -> TrainConfig {
    TrainConfig {
        model: ModelConfig { vocab: 257, ctx: 32, d_model: 32, n_layer: 2, n_head: 2, d_ff: 64, steps: Steps::Shared },
        seed: 5,
        steps,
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
        tokenizer: None,
        micro_batch: None,
        validation_sequences: None,
        corpus: None,
        dialogue_base: None, dialogue_packing: None, replay_per_million: None,
    }
}

fn corpus() -> TokenStream {
    let docs: Vec<Vec<u32>> = (0..200).map(|i| encode_document(&format!("the cat {} sleeps. the dogs sleep.", i % 7))).collect();
    TokenStream::pack(docs, 5)
}

/// Trains `state` with `stepper` up to `stop_at`; returns the step losses.
fn run(cfg: &TrainConfig, state: &mut TrainState, stepper: &mut dyn Stepper, stop_at: u64, ckpt: Option<&std::path::Path>) -> Vec<f64> {
    let layout = Layout::new(cfg.model);
    let valid = TokenDocs::bytes_v1(&["the cat 3 sleeps.".to_owned()]);
    let mut losses = Vec::new();
    train(cfg, &layout, &corpus(), &valid, None, state, stepper, 2, stop_at, ckpt, |e| {
        if let Event::Step(s) = e {
            losses.push(s.loss);
        }
        Ok(())
    })
    .unwrap();
    losses
}

#[test]
fn training_follows_the_oracle_trajectory() {
    let _device = device_lock();
    let cfg = config(40);
    let layout = Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, cfg.seed);
    let Ok(mut mixed) = MixedStepper::new(&cfg, &layout, &fresh, 0) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let (mut a, mut b) = (fresh.clone(), fresh);
    let got = run(&cfg, &mut a, &mut mixed, u64::MAX, None);
    let want = run(&cfg, &mut b, &mut ReferenceStepper::new(&cfg, &layout), u64::MAX, None);
    // Validation on the device reads the trained master weights in place.
    let docs: Vec<String> = (0..9).map(|i| format!("the dogs {i} sleep. the cat sleeps.")).collect();
    let on_device = mixed.language(&layout, &a, &TokenDocs::bytes_v1(&docs), 1, false).unwrap().bits_per_byte;
    let on_cpu = language(&mut ModelScorer { layout: &layout, params: &a.params }, &docs, 2).unwrap().bits_per_byte;
    assert!((on_device - on_cpu).abs() < 1e-6 * on_cpu, "validation {on_device} vs {on_cpu}");
    let worst = max_error(got.iter().zip(&want).map(|(g, w)| (g - w).abs() / w));
    eprintln!("losses {:.4} -> {:.4} (oracle {:.4} -> {:.4}); worst relative step-loss gap {worst:.3e}", got[0], got[got.len() - 1], want[0], want[want.len() - 1]);
    assert_eq!(got.len(), want.len());
    assert!(worst < 5e-3, "loss trajectory departs from the oracle by {worst}");
    assert!(got[got.len() - 1] < got[0] * 0.75, "training did not learn: {got:?}");
    assert!(rel_l2(&a.params, &b.params) < 2e-2, "final weights differ by {}", rel_l2(&a.params, &b.params));
}

/// The full run replays step 13 from its graph while the resumed run runs it
/// directly (a stepper's first step), so bitwise equality also shows that the
/// graph replays the step exactly.
#[test]
fn training_is_bitwise_reproducible_and_resumes_bitwise() {
    let _device = device_lock();
    let cfg = config(30);
    let layout = Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, cfg.seed);
    let stepper = |state: &TrainState| MixedStepper::new(&cfg, &layout, state, 0);
    let Ok(mut first) = stepper(&fresh) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let mut full = fresh.clone();
    run(&cfg, &mut full, &mut first, u64::MAX, None);
    let mut again = fresh.clone();
    run(&cfg, &mut again, &mut stepper(&fresh).unwrap(), u64::MAX, None);
    assert!(again.params == full.params && again.m == full.m && again.v == full.v, "two runs differ");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ckpt.safetensors");
    let mut part = fresh.clone();
    run(&cfg, &mut part, &mut stepper(&fresh).unwrap(), 13, Some(&path));
    let mut loaded = load_checkpoint(&fs::read(&path).unwrap()).unwrap();
    assert_eq!((loaded.state.step, &loaded.state.params), (13, &part.params));
    run(&cfg, &mut loaded.state, &mut stepper(&part).unwrap(), u64::MAX, None);
    assert!(loaded.state.params == full.params, "resume is not bitwise identical");
}

#[test]
fn assistant_only_gradients_and_graph_normalization_match_the_oracle() {
    use crate::training::{target_count, IGNORE_TARGET};
    let _device = device_lock();
    let mut cfg = config(5);
    cfg.model.vocab = 300;
    cfg.micro_batch = Some(2);
    let layout = Layout::new(cfg.model);
    let mut device = TrainState::fresh(&layout, 77);
    let mut cpu = device.clone();
    let Ok(mut engine) = MixedEngine::build(&layout, (cfg.batch_sequences, cfg.micro_batch), &device, 0) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let mut oracle = ReferenceStepper::new(&cfg, &layout);
    let mut rng = Rng::new(99);
    let span = cfg.model.ctx + 1;
    let windows: Vec<u32> = (0..cfg.batch_sequences * span).map(|_| rng.below(300) as u32).collect();
    let target_mask = |period: usize| -> Vec<u32> {
        windows.chunks(span).flat_map(|w| w[1..].iter().copied()).enumerate().map(|(i, token)| if i.is_multiple_of(period) { token } else { IGNORE_TARGET }).collect()
    };
    let targets = target_mask(3);
    let scale = 1.0 / target_count(&windows, Some(&targets), cfg.model.ctx).unwrap() as f32;
    let (expected, cpu_grad) = reference::batch_gradient_targets(&layout, &device.params, &windows, Some(&targets), scale);
    let actual = engine.gradients_targets(&windows, Some(&targets), scale).unwrap();
    assert!((actual - expected).abs() / expected < 1e-4, "masked NLL: {actual} vs {expected}");
    let gradient_error = rel_l2(&engine.gradient_host().unwrap(), &cpu_grad);
    eprintln!("assistant targets: NLL {actual} vs {expected}; gradient relative L2 {gradient_error:.3e}");
    assert!(gradient_error < 1e-2);
    drop(engine);
    let mut mixed = MixedStepper::new(&cfg, &layout, &device, 0).unwrap();
    // Every replay has a different count of targets. The captured graph must
    // read the current scale, and accumulate across all micro-batches.
    for period in [2, 5, 3, 7, 1] {
        let targets = target_mask(period);
        let lr = cfg.lr_at(device.step);
        let (a, _) = mixed.step_targets(&windows, Some(&targets), &mut device, lr).unwrap();
        let (b, _) = oracle.step_targets(&windows, Some(&targets), &mut cpu, lr).unwrap();
        assert!((a - b).abs() / b < 0.015, "masked step: {a} vs {b}");
        device.step += 1;
        cpu.step += 1;
    }
    mixed.sync(&mut device).unwrap();
    assert!(rel_l2(&device.params, &cpu.params) < 0.02);
    assert!(rel_l2(&device.m, &cpu.m) < 0.025);
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let docs = TokenDocs { docs: vec![vec![BOS, USER, 10, 11, END_OF_TURN, ASSISTANT, 12, 13, END_OF_TURN]], bytes: 2 };
    let gpu = mixed.language(&layout, &device, &docs, 1, true).unwrap().bits_per_byte;
    let cpu = crate::evaluation::windows::dialogue_tokens(&mut ModelScorer { layout: &layout, params: &device.params }, cfg.model.ctx, &docs, 2).unwrap().bits_per_byte;
    assert!((gpu - cpu).abs() < 1e-6 * cpu, "assistant validation {gpu} vs {cpu}");
    assert!(mixed.step_targets(&windows, Some(&vec![IGNORE_TARGET; cfg.batch_sequences * cfg.model.ctx]), &mut device, 0.01).is_err());
}

#[test]
fn packed_dialogue_gradients_and_graph_match_the_cpu_oracle() {
    use crate::training::{CorpusInput, DialoguePacking, PackedDialogue, StepBatch};
    use noetaryn_store::Digest;
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let _device = device_lock();
    let mut cfg = config(5);
    cfg.model.vocab = 300;
    cfg.batch_sequences = 2;
    cfg.micro_batch = Some(1);
    cfg.dialogue_packing = Some(DialoguePacking::BestFitV1);
    cfg.tokenizer = Some(Digest::of(b"generated tokenizer"));
    cfg.corpus = Some(CorpusInput { token_manifest: Digest::of(b"generated corpus"), selection: Default::default(), valid_per_million: 1000 });
    cfg.dialogue_base = Some(Digest::of(b"generated base"));
    cfg.validate().unwrap();
    let layout = Layout::new(cfg.model);
    let mut gpu = TrainState::fresh(&layout, 77);
    let mut cpu = gpu.clone();
    let docs: Vec<Vec<u32>> = (0..20u32).map(|i| {
        let mut doc = vec![BOS, USER, i + 10, END_OF_TURN, ASSISTANT];
        doc.extend((0..i % 9 + 1).map(|j| 40 + j));
        doc.push(END_OF_TURN);
        doc
    }).collect();
    let stream = TokenStream::pack(docs, 9);
    let logical = stream.dialogue_windows(cfg.model.ctx).unwrap();
    let packed = PackedDialogue::new(logical.clone(), cfg.model.ctx).unwrap();
    let count = packed.totals().unwrap().packs as usize;
    assert!(count < logical.len());
    let make_batch = |phase: usize| {
        let (mut windows, mut targets, mut slots, mut scratch) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..cfg.batch_sequences {
            packed.append((phase + i) % count, &stream, &mut windows, &mut targets, &mut slots, &mut scratch).unwrap();
        }
        (windows, targets, slots)
    };
    let (windows, targets, slots) = make_batch(0);
    let batch = StepBatch { windows: &windows, targets: Some(&targets), slots: Some(&slots) };
    let scale = 1.0 / batch.validate(cfg.model.ctx, true).unwrap() as f32;
    let (expected, gradient) = reference::batch_gradient_input(&layout, &gpu.params, batch, scale);
    let Ok(mut engine) = MixedEngine::build_with_slots(&layout, (cfg.batch_sequences, cfg.micro_batch), &gpu, 0, true) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let actual = engine.gradients_batch(batch, scale).unwrap();
    assert!((actual - expected).abs() / expected < 1e-4);
    assert!(rel_l2(&engine.gradient_host().unwrap(), &gradient) < 1e-2);
    drop(engine);
    let mut mixed = MixedStepper::new(&cfg, &layout, &gpu, 0).unwrap();
    let mut reference = ReferenceStepper::new(&cfg, &layout);
    for phase in 0..5 {
        let (windows, targets, slots) = make_batch(phase);
        let batch = StepBatch { windows: &windows, targets: Some(&targets), slots: Some(&slots) };
        let lr = cfg.lr_at(gpu.step);
        let (a, _) = mixed.step_batch(batch, &mut gpu, lr).unwrap();
        let (b, _) = reference.step_batch(batch, &mut cpu, lr).unwrap();
        assert!((a - b).abs() / b < 0.015);
        gpu.step += 1;
        cpu.step += 1;
    }
    mixed.sync(&mut gpu).unwrap();
    assert!(rel_l2(&gpu.params, &cpu.params) < 0.02);
    assert!(rel_l2(&gpu.m, &cpu.m) < 0.025);
}
