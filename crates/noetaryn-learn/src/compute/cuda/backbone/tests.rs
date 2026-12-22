// SPDX-License-Identifier: Apache-2.0
//! The engine against the CPU reference on a batch of windows, with every
//! mixer kind in every stack, RoPE and NoPE attention, shared and isolated
//! trace steps.

use super::*;
use crate::backbone::{AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Objective, Recursion};
use crate::compute::cuda::{device_lock, libraries_present};
use crate::model::Steps;
use crate::support::rng::Rng;

fn layout(steps: Steps) -> BackboneLayout {
    shaped(steps, 16, DeltaShape { heads: 2, key_dim: 4, value_dim: 6, conv: 3 })
}

fn shaped(steps: Steps, ctx: usize, delta: DeltaShape) -> BackboneLayout {
    BackboneLayout::new(BackboneConfig {
        vocab: 300,
        ctx,
        d_model: 16,
        prelude: "GA".parse().unwrap(),
        core: "AG".parse().unwrap(),
        coda: "G".parse().unwrap(),
        attention: AttentionShape { heads: 4, kv_heads: 2, head_dim: 4, window: 5, rope_base: 10_000.0 },
        delta,
        d_ff: 24,
        recursion: Recursion { inner: 2, outer: 2, halt_threshold: 0.5 },
        steps,
    })
}

#[test]
fn engine_gradient_matches_the_reference() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for steps in [Steps::Shared, Steps::Isolated] {
        let layout = layout(steps);
        let mut params = layout.init(5);
        layout.perturb(&mut params, &mut Rng::stream(5, "engine-test"), 0.1);
        let report = parity(&layout, &params, Objective { entropy: 0.1, deep_supervision: 0.3 }, 0, 3, 9).unwrap();
        assert!(report.passed, "{steps:?}: {report:?}");
    }
}

/// The recurrence's scan over several segments: its adjoint recomputes
/// each from the stored states, traces continue from branch tokens in
/// earlier segments, the last segment is partial, the head's key channels
/// fill two lanes per column with padding channels, and its value columns
/// spread over a full block and a partial one with padding lanes.
#[test]
fn the_scan_spans_segments() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for steps in [Steps::Shared, Steps::Isolated] {
        let layout = shaped(steps, 40, DeltaShape { heads: 2, key_dim: 12, value_dim: 70, conv: 3 });
        let mut params = layout.init(6);
        layout.perturb(&mut params, &mut Rng::stream(6, "scan-test"), 0.1);
        let report = parity(&layout, &params, Objective { entropy: 0.1, deep_supervision: 0.3 }, 0, 3, 11).unwrap();
        assert!(report.passed, "{steps:?}: {report:?}");
    }
}

/// Each update of the training stepper matches the reference backend's from
/// the same state (trajectories themselves drift apart: Muon's
/// orthogonalization lifts FP32 differences in weak singular directions
/// to full-size updates). The losses
/// agree to FP32 accumulation, which a wrong loss scale, micro-batch sum,
/// learning rate or bias-correction step would break by orders of
/// magnitude. The gradient norms agree to the gradient's own FP32
/// sensitivity, up to 1e-2 (BACKBONE.md, "Engine qualification").
#[test]
fn stepper_follows_the_reference_backend() {
    use crate::training::backbone::tests::{config, data, ReferenceBackend};
    use crate::training::backbone::BackboneBackend;
    use crate::training::TrainState;
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let cfg = config(Steps::Isolated);
    let layout = BackboneLayout::new(cfg.backbone.clone());
    let mut state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
    let mut device = BackboneStepper::new(0, &layout, cfg.optimizer, cfg.objective, cfg.micro_batch, &state).unwrap();
    let mut reference = ReferenceBackend::new(&cfg, &layout, &state);
    let (stream, _) = data();
    let mut sampler = Rng::new(2);
    let span = cfg.backbone.ctx + 1;
    for step in 0..3 {
        let windows: Vec<Vec<u32>> = (0..cfg.batch_sequences).map(|_| {
            let mut w = Vec::new();
            stream.window(sampler.index(stream.len() - span + 1), span, &mut w);
            w
        }).collect();
        let lr = cfg.lr_at(step);
        device.sync(&mut state).unwrap();
        (reference.state.params, reference.state.m, reference.state.v) = (state.params.clone(), state.m.clone(), state.v.clone());
        let (a, na) = device.step(&windows, step, lr).unwrap();
        let (b, nb) = reference.step(&windows, step, lr).unwrap();
        let rel = |x: f64, y: f64| (x - y).abs() / y.abs().max(1e-12);
        assert_eq!(a.count, b.count);
        assert!(rel(a.nll, b.nll) < 1e-4 && rel(a.value, b.value) < 1e-4 && rel(na, nb) < 1e-2, "step {step}: {a:?} vs {b:?}, norm {na} vs {nb}");
    }
}

/// A run resumed from a device checkpoint writes the same checkpoint as
/// the uninterrupted run: the device update is deterministic.
#[test]
fn device_training_resumes_bit_for_bit() {
    use crate::training::backbone::tests::{config, data};
    use crate::training::backbone::{load_backbone_checkpoint, train_backbone};
    use crate::training::TrainState;
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let cfg = config(Steps::Isolated);
    let (stream, valid) = data();
    let run = |dir: &std::path::Path, stop_at: u64, resume: bool| -> Vec<u8> {
        let path = dir.join("checkpoint.safetensors");
        let (layout, mut state) = if resume {
            let loaded = load_backbone_checkpoint(&std::fs::read(&path).unwrap()).unwrap();
            (loaded.layout, loaded.state)
        } else {
            let layout = BackboneLayout::new(cfg.backbone.clone());
            let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
            (layout, state)
        };
        let mut device = BackboneStepper::new(0, &layout, cfg.optimizer, cfg.objective, cfg.micro_batch, &state).unwrap();
        train_backbone(&cfg, &layout, &stream, &valid, &mut state, &mut device, stop_at, Some(&path), |_| Ok(())).unwrap();
        std::fs::read(&path).unwrap()
    };
    let (straight, split) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let whole = run(straight.path(), 4, false);
    run(split.path(), 2, false);
    assert!(whole == run(split.path(), 4, true), "the resumed device run's checkpoint differs");
}

/// Device inference follows the reference exit rule: with shared and
/// isolated steps, at the layout's threshold and at full depth.
#[test]
fn inference_matches_the_reference() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for steps in [Steps::Shared, Steps::Isolated] {
        for threshold in [0.5, 1.0] {
            let mut config = layout(steps).config;
            config.recursion.halt_threshold = threshold;
            let layout = BackboneLayout::new(config);
            let mut params = layout.init(5);
            layout.perturb(&mut params, &mut Rng::stream(5, "infer-test"), 0.1);
            let report = infer_parity(&layout, &params, 0, 3, 9).unwrap();
            let outer = layout.config.recursion.outer as f64;
            assert!(report.passed && 2 * report.ambiguous < report.rows && report.ties < report.compared, "{steps:?} {threshold}: {report:?}");
            assert!(if threshold == 1.0 { report.mean_depth == outer } else { report.mean_depth < outer }, "{report:?}");
        }
    }
}

/// The device scorer agrees with the reference scorer on documents and
/// greedy continuations.
#[test]
fn device_scorer_agrees_with_the_reference() {
    use crate::evaluation::backbone::BackboneScorer;
    use crate::evaluation::scoring::Scorer;
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let layout = layout(Steps::Isolated);
    let mut params = layout.init(5);
    layout.perturb(&mut params, &mut Rng::stream(6, "scorer-test"), 0.1);
    let mut rng = Rng::new(8);
    let docs: Vec<Vec<u32>> = [5, 17, 30, 9].iter().map(|&n| std::iter::once(256).chain((1..n).map(|_| rng.below(256) as u32)).collect()).collect();
    let mut reference = BackboneScorer { layout: &layout, params: &params };
    let mut device = BackboneInference::new(0, &layout, &params, 3).unwrap();
    let (want, got) = (reference.doc_bits(&docs, 4).unwrap(), device.doc_bits(&docs, 1).unwrap());
    for (w, g) in want.iter().zip(&got) {
        assert!(w.1 == g.1 && (w.0 - g.0).abs() <= 1e-4 * w.0, "{want:?} vs {got:?}");
    }
    let prompts: Vec<Vec<u32>> = docs.iter().map(|d| d[..4].to_vec()).collect();
    assert_eq!(reference.greedy(&prompts, 6, 4).unwrap(), device.greedy(&prompts, 6, 1).unwrap());
}
