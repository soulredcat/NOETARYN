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
    BackboneLayout::new(config(steps, ctx, delta))
}

fn config(steps: Steps, ctx: usize, delta: DeltaShape) -> BackboneConfig {
    BackboneConfig {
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
    }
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

/// Attention over several tiles in the whole engine: 100 positions (three
/// full tiles of 32 and a partial one), RoPE windows of 40 that cross tile
/// boundaries, NoPE layers over the whole causal context, three query heads
/// per key/value head, with isolated steps the holes of trace steps, and
/// head dimensions that fill one partial, several and all four column
/// groups of a thread's output block.
#[test]
fn the_attention_spans_tiles() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for (steps, head_dim) in [(Steps::Shared, 6), (Steps::Isolated, 6), (Steps::Isolated, 40), (Steps::Shared, 64)] {
        let mut config = config(steps, 100, DeltaShape { heads: 2, key_dim: 4, value_dim: 6, conv: 3 });
        config.attention = AttentionShape { heads: 6, kv_heads: 2, head_dim, window: 40, rope_base: 10_000.0 };
        let layout = BackboneLayout::new(config);
        let mut params = layout.init(8);
        layout.perturb(&mut params, &mut Rng::stream(8, "attention-tile-test"), 0.1);
        let report = parity(&layout, &params, Objective { entropy: 0.1, deep_supervision: 0.3 }, 0, 2, 13).unwrap();
        assert!(report.passed, "{steps:?}, head dimension {head_dim}: {report:?}");
    }
}

/// The slots of [`the_attention_core_follows_the_slots`]: 70 rows that
/// continue the plain positions (the last 30 a long trace step), then a new
/// step whose positions restart at 40 and whose hole skips rows 40 to 69.
fn slot(i: usize) -> (i32, [i32; 2]) {
    if i < 70 { (i as i32, [0, 0]) } else { (i as i32 - 30, [40, 70]) }
}

/// The attention core and its adjoint against an f64 reference on slots
/// where later rows of a query tile see keys its first rows do not: under a
/// window of 24, rows 64 to 67 of the third query tile see no key before
/// 41, while row 70 sees keys 17 to 39, in the first two key tiles.
#[test]
fn the_attention_core_follows_the_slots() {
    use super::attention::{core_backward, core_forward, Core};
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let (t, heads, kvh, dim, window) = (96, 4, 2, 8, 24);
    let sees = |i: usize, j: usize| {
        let ((pi, hole), (pj, _)) = (slot(i), slot(j));
        j <= i && !(hole[0] as usize <= j && j < hole[1] as usize) && pi - pj < window
    };
    let mut rng = Rng::stream(4, "attention-core-test");
    let mut draw = |n: usize| (0..n).map(|_| (2.0 * rng.f64() - 1.0) as f32 as f64).collect::<Vec<f64>>();
    let (q, k, v, dy) = (draw(t * heads * dim), draw(t * kvh * dim), draw(t * kvh * dim), draw(t * heads * dim));
    let (mut y, mut dq, mut dk, mut dv) = (vec![0.0; q.len()], vec![0.0; q.len()], vec![0.0; k.len()], vec![0.0; v.len()]);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let scale = f64::from(1.0 / (dim as f32).sqrt());
    for i in 0..t {
        for h in 0..heads {
            let (at, kv) = ((i * heads + h) * dim, |j: usize| (j * kvh + h / (heads / kvh)) * dim);
            let keys: Vec<usize> = (0..t).filter(|&j| sees(i, j)).collect();
            let s: Vec<f64> = keys.iter().map(|&j| dot(&q[at..at + dim], &k[kv(j)..kv(j) + dim]) * scale).collect();
            let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
            let p: Vec<f64> = s.iter().map(|x| (x - top).exp() / z).collect();
            let dp: Vec<f64> = keys.iter().map(|&j| dot(&dy[at..at + dim], &v[kv(j)..kv(j) + dim])).collect();
            let delta: f64 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();
            for (n, &j) in keys.iter().enumerate() {
                let ds = p[n] * (dp[n] - delta) * scale;
                for e in 0..dim {
                    y[at + e] += p[n] * v[kv(j) + e];
                    dq[at + e] += ds * k[kv(j) + e];
                    dk[kv(j) + e] += ds * q[at + e];
                    dv[kv(j) + e] += p[n] * dy[at + e];
                }
            }
        }
    }
    let stream = cudarc::driver::CudaContext::new(0).unwrap().default_stream();
    let mut dev = device::Dev::new(stream.clone(), 1).unwrap();
    let slots: Vec<(i32, [i32; 2])> = (0..t).map(slot).collect();
    let [pos, hole0, hole1] = [0, 1, 2].map(|f| dev.upload(&slots.iter().map(|s| [s.0, s.1[0], s.1[1]][f]).collect::<Vec<i32>>()).unwrap());
    let [qb, kb, vb, gb] = [&q, &k, &v, &dy].map(|x| dev.upload(&x.iter().map(|&a| a as f32).collect::<Vec<f32>>()).unwrap());
    let [yb, lse, delta] = [q.len(), t * heads, t * heads].map(|n| dev.buf(n).unwrap());
    let grads = [q.len(), k.len(), v.len()].map(|n| dev.buf(n).unwrap());
    let core = Core { pos: pos.ptr, hole0: hole0.ptr, hole1: hole1.ptr, seqs: 1, t, heads, kvh, dim, window };
    let qkv = [qb.ptr, kb.ptr, vb.ptr];
    core_forward(&dev, &core, qkv, yb.ptr, lse.ptr).unwrap();
    core_backward(&dev, &core, qkv, (yb.ptr, lse.ptr), gb.ptr, delta.ptr, grads.each_ref().map(|b| b.ptr)).unwrap();
    let host = |b: &super::super::Buf<f32>| stream.clone_dtoh(&b._slice).unwrap().into_iter().map(f64::from).collect::<Vec<f64>>();
    let worst = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs())).fold(0.0, f64::max);
    assert!(worst(&y, &host(&yb)) < 1e-5, "outputs differ by {}", worst(&y, &host(&yb)));
    for (name, (want, got)) in ["q", "k", "v"].iter().zip([&dq, &dk, &dv].into_iter().zip(&grads)) {
        assert!(worst(want, &host(got)) < 1e-4, "d{name} differs by {}", worst(want, &host(got)));
    }
}

/// The recurrence over several chunks in the whole engine: trace steps in
/// later chunks continue from a branch token in the first, the last chunk
/// is partial, and the value columns spread over full and partial blocks.
#[test]
fn the_recurrence_spans_chunks() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for steps in [Steps::Shared, Steps::Isolated] {
        let layout = shaped(steps, 40, DeltaShape { heads: 2, key_dim: 12, value_dim: 70, conv: 3 });
        let mut params = layout.init(6);
        layout.perturb(&mut params, &mut Rng::stream(6, "chunk-span-test"), 0.1);
        let report = parity(&layout, &params, Objective { entropy: 0.1, deep_supervision: 0.3 }, 0, 3, 11).unwrap();
        assert!(report.passed, "{steps:?}: {report:?}");
    }
}

/// Chains of two sequences of 40 rows (chunks of 16, 16 and 8): in the
/// first, branch rows 4, 15 (a chunk's last row) and 22 replace each other,
/// with steps continuing from each within and across chunks; in the
/// second, chains restart at rows 8 and 32, and steps in the last chunk
/// continue from row 15 through a chunk without a branch row.
fn crossing_chains() -> Vec<Option<usize>> {
    let jumps: [&[(usize, usize)]; 2] = [&[(9, 4), (13, 4), (18, 15), (26, 22), (35, 22), (38, 22)], &[(34, 15), (37, 15)]];
    let mut pred = Vec::new();
    for (s, jumps) in jumps.iter().enumerate() {
        for t in 0..40 {
            let restart = t == 0 || (s == 1 && (t == 8 || t == 32));
            let jump = jumps.iter().find(|j| j.0 == t).map(|j| j.1);
            pred.push(if restart { None } else { Some(40 * s + jump.unwrap_or(t - 1)) });
        }
    }
    pred
}

/// The device recurrence and its adjoint against the sequential ones (f64)
/// on [`crossing_chains`], with value columns over a full and a partial
/// block.
#[test]
fn the_recurrence_follows_chains_across_chunks() {
    use super::recur::{self, Chains, Inputs, RecurScratch, RecurTape};
    use crate::backbone::sublayer_tests::sequential;
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let (seqs, t, dims) = (2, 40, (3, 20, 11));
    let pred = crossing_chains();
    let (nk, nv) = (seqs * t * dims.0 * dims.1, seqs * t * dims.0 * dims.2);
    let mut rng = Rng::stream(3, "chunk-test");
    let mut draw = |n: usize, lo: f64, hi: f64| (0..n).map(|_| (lo + (hi - lo) * rng.f64()) as f32 as f64).collect::<Vec<f64>>();
    let k: Vec<f64> = draw(nk, -1.0, 1.0).chunks(dims.1).flat_map(|r| {
        let norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        r.iter().map(move |v| (v / norm) as f32 as f64).collect::<Vec<_>>()
    }).collect();
    let x = [draw(nk, -1.0, 1.0), k, draw(nv, -1.0, 1.0), draw(nk, 0.0, 1.0), draw(nv, 0.0, 1.0), draw(nk, 0.3, 1.0)];
    let dout = draw(nv, -1.0, 1.0);
    let (want, want_grads) = sequential([&x[0], &x[1], &x[2], &x[3], &x[4], &x[5]], &dout, &pred, dims);

    let stream = cudarc::driver::CudaContext::new(0).unwrap().default_stream();
    let mut dev = device::Dev::new(stream.clone(), 1).unwrap();
    let layout = shaped(Steps::Isolated, t, DeltaShape { heads: dims.0, key_dim: dims.1, value_dim: dims.2, conv: 3 });
    let shape = tape::Dims::new(&layout, seqs);
    let (scratch, tape) = (RecurScratch::new(&mut dev, &layout, &shape).unwrap(), RecurTape::new(&mut dev, &shape).unwrap());
    let rows: Vec<i32> = pred.iter().map(|p| p.map_or(-1, |p| p as i32)).collect();
    let flags = delta::branches(&rows, t).unwrap();
    let (rows, flags) = (dev.upload(&rows).unwrap(), dev.upload(&flags).unwrap());
    let f32s = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<f32>>();
    let bufs: Vec<_> = x.iter().chain([&dout]).map(|v| dev.upload(&f32s(v)).unwrap()).collect();
    let (out, grads) = (dev.buf(nv).unwrap(), [nk, nk, nv, nk, nv, nk].map(|n| dev.buf(n).unwrap()));
    let io = |b: &[&super::super::Buf<f32>]| Inputs { q: b[0].ptr, k: b[1].ptr, v: b[2].ptr, erase: b[3].ptr, write: b[4].ptr, alpha: b[5].ptr };
    let (inputs, chains) = (io(&bufs.iter().collect::<Vec<_>>()), Chains { pred: rows.ptr, branch: flags.ptr });
    recur::forward(&dev, &shape, chains, &scratch, inputs, &tape, out.ptr).unwrap();
    recur::backward(&dev, &shape, chains, &scratch, inputs, &tape, (bufs[6].ptr, io(&grads.iter().collect::<Vec<_>>()))).unwrap();
    let host = |b: &super::super::Buf<f32>| stream.clone_dtoh(&b._slice).unwrap().into_iter().map(f64::from).collect::<Vec<f64>>();
    let worst = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs())).fold(0.0, f64::max);
    assert!(worst(&want, &host(&out)) < 1e-5, "outputs differ by {}", worst(&want, &host(&out)));
    for (name, (w, g)) in ["q", "k", "v", "erase", "write", "alpha"].iter().zip(want_grads.iter().zip(&grads)) {
        assert!(worst(w, &host(g)) < 1e-4, "d{name} differs by {}", worst(w, &host(g)));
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
