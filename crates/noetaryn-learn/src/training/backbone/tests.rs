// SPDX-License-Identifier: Apache-2.0
//! Backbone training on the CPU reference: a resumed run continues the
//! uninterrupted run's trajectory byte for byte, a decay branched from a
//! stable checkpoint is the run planned with its length, validation scores
//! every token once, and checkpoints refuse what is not their layout.

use std::fs;

use super::*;
use crate::backbone::{gradient, loss, update, AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Hybrid, Loss, Objective, Recursion};
use crate::evaluation::scoring::TokenDocs;
use crate::model::Steps;
use crate::support::rng::Rng;
use crate::training::{TokenStream, TrainState};

pub(crate) fn config(steps: Steps) -> BackboneTrainConfig {
    BackboneTrainConfig {
        backbone: BackboneConfig {
            vocab: 300,
            ctx: 16,
            d_model: 16,
            prelude: "GA".parse().unwrap(),
            core: "AG".parse().unwrap(),
            coda: "G".parse().unwrap(),
            attention: AttentionShape { heads: 4, kv_heads: 2, head_dim: 4, window: 5, rope_base: 10_000.0 },
            delta: DeltaShape { heads: 2, key_dim: 4, value_dim: 6, conv: 3 },
            d_ff: 24,
            recursion: Recursion { inner: 1, outer: 2, halt_threshold: 0.5 },
            steps,
        },
        optimizer: Hybrid::default(),
        objective: Objective { entropy: 0.1, deep_supervision: 0.3 },
        seed: 3,
        steps: 4,
        batch_sequences: 4,
        micro_batch: 2,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 1,
        schedule: Schedule::Cosine,
        log_every: 1,
        eval_every: 2,
        checkpoint_every: 2,
        tokenizer: None,
        corpus: None,
        mixture: None,
    }
}

/// Training documents and a validation set with one document longer than
/// a context, so it is scored over several windows.
pub(crate) fn data() -> (TokenStream, TokenDocs) {
    let mut rng = Rng::new(11);
    let mut doc = |len: usize| -> Vec<u32> { (0..len).map(|_| rng.below(256) as u32).collect() };
    let train = (0..12).map(|i| doc(10 + 3 * i)).collect();
    let valid = vec![doc(9), doc(17), doc(40)];
    let bytes = valid.iter().map(|d| d.len() as u64).sum();
    (TokenStream::pack(train, 5), TokenDocs { docs: valid, bytes })
}

/// The f64 reference with the hybrid update on the host.
pub(crate) struct ReferenceBackend {
    pub(crate) layout: BackboneLayout,
    pub(crate) optimizer: Hybrid,
    pub(crate) weights: Objective,
    pub(crate) state: TrainState,
}

impl ReferenceBackend {
    pub(crate) fn new(cfg: &BackboneTrainConfig, layout: &BackboneLayout, state: &TrainState) -> Self {
        Self { layout: layout.clone(), optimizer: cfg.optimizer, weights: cfg.objective, state: state.clone() }
    }

    fn p64(&self) -> Vec<f64> {
        self.state.params.iter().map(|&x| f64::from(x)).collect()
    }
}

fn add(total: &mut Loss, l: Loss) {
    (total.value, total.nll, total.count) = (total.value + l.value, total.nll + l.nll, total.count + l.count);
}

impl BackboneBackend for ReferenceBackend {
    fn step(&mut self, windows: &[Vec<u32>], step: u64, lr: f32) -> std::io::Result<(Loss, f64)> {
        let p = self.p64();
        let scale = 1.0 / (windows.len() * self.layout.config.ctx) as f64;
        let (mut total, mut grad) = (Loss { value: 0.0, nll: 0.0, count: 0 }, vec![0.0f64; self.layout.total]);
        for w in windows {
            let (l, g) = gradient(&self.layout, &p, w, None, scale, self.weights);
            add(&mut total, l);
            grad.iter_mut().zip(g).for_each(|(a, b)| *a += b);
        }
        let grad: Vec<f32> = grad.iter().map(|&g| g as f32).collect();
        self.state.step = step;
        let norm = update(&self.optimizer, &self.layout, &grad, &mut self.state, lr);
        Ok((total, norm))
    }

    fn loss(&mut self, windows: &[Vec<u32>], targets: &[u32]) -> std::io::Result<Loss> {
        let (p, ctx) = (self.p64(), self.layout.config.ctx);
        let mut total = Loss { value: 0.0, nll: 0.0, count: 0 };
        for (w, t) in windows.iter().zip(targets.chunks(ctx)) {
            add(&mut total, loss(&self.layout, &p, w, Some(t), 1.0, self.weights));
        }
        Ok(total)
    }

    fn sync(&mut self, state: &mut TrainState) -> std::io::Result<()> {
        (state.params, state.m, state.v) = (self.state.params.clone(), self.state.m.clone(), self.state.v.clone());
        Ok(())
    }
}

/// Trains `cfg` to `stop_at` from a fresh state or from the checkpoint in
/// `dir`; returns the checkpoint written last.
fn run(dir: &std::path::Path, stop_at: u64, resume: bool) -> Vec<u8> {
    let cfg = config(Steps::Isolated);
    let path = dir.join("checkpoint.safetensors");
    let (layout, mut state) = if resume {
        let loaded = load_backbone_checkpoint(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(loaded.config, cfg);
        (loaded.layout, loaded.state)
    } else {
        let layout = BackboneLayout::new(cfg.backbone.clone());
        let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
        (layout, state)
    };
    let (stream, valid) = data();
    let mut backend = ReferenceBackend::new(&cfg, &layout, &state);
    let summary = train_backbone(&cfg, &layout, &stream, &valid, &mut state, &mut backend, stop_at, Some(&path), |_| Ok(())).unwrap();
    assert_eq!(summary.final_step, stop_at.min(cfg.steps));
    assert!(summary.final_valid.unwrap().bits_per_byte.is_finite());
    fs::read(&path).unwrap()
}

#[test]
fn resumed_training_continues_the_same_trajectory() {
    let (straight, split) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let whole = run(straight.path(), 4, false);
    run(split.path(), 2, false);
    let resumed = run(split.path(), 4, true);
    assert!(whole == resumed, "the resumed run's checkpoint differs");
    let first = load_backbone_checkpoint(&whole).unwrap();
    let fresh = BackboneLayout::new(config(Steps::Isolated).backbone).init(3);
    assert_ne!(first.state.params, fresh, "training changed nothing");
}

#[test]
fn validation_scores_each_token_once() {
    let cfg = config(Steps::Isolated);
    let layout = BackboneLayout::new(cfg.backbone.clone());
    let state = TrainState::initialized(layout.init(1), 1);
    let (_, valid) = data();
    let mut backend = ReferenceBackend::new(&cfg, &layout, &state);
    let metrics = backbone_language(&mut backend, cfg.backbone.ctx, cfg.micro_batch, &valid).unwrap();
    // The first two documents fit one window: their loss is direct.
    let p: Vec<f64> = state.params.iter().map(|&x| f64::from(x)).collect();
    let short = TokenDocs { docs: valid.docs[..2].to_vec(), bytes: 26 };
    let direct: f64 = short.docs.iter().map(|d| {
        let mut w = d.clone();
        w.resize(17, noetaryn_tokenizer::bpe::BOS);
        let t: Vec<u32> = (1..17).map(|i| if i < d.len() { d[i] } else { crate::training::IGNORE_TARGET }).collect();
        loss(&layout, &p, &w, Some(&t), 1.0, cfg.objective).nll
    }).sum();
    let windowed = backbone_language(&mut backend, cfg.backbone.ctx, cfg.micro_batch, &short).unwrap();
    assert!((windowed.bits_per_byte - direct / std::f64::consts::LN_2 / 26.0).abs() < 1e-12, "{windowed:?} vs {direct}");
    assert!(metrics.bits_per_byte.is_finite() && metrics.bits_per_byte > windowed.bits_per_byte * 0.5);
}

#[test]
fn checkpoints_refuse_foreign_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = run(dir.path(), 2, false);
    let saved = load_backbone_checkpoint(&bytes).unwrap();
    // The same tensors under a configuration of another layout.
    let mut other = saved.config.clone();
    other.backbone.d_ff = 32;
    let path = dir.path().join("foreign.safetensors");
    save_backbone_checkpoint(&path, &other, &saved.layout, &saved.state).unwrap();
    let err = load_backbone_checkpoint(&fs::read(&path).unwrap()).unwrap_err();
    assert!(err.to_string().contains("wrong shape"), "{err}");
    assert!(load_backbone_checkpoint(&bytes[..bytes.len() - 4]).is_err(), "a truncated checkpoint loaded");
}

fn wsd(steps: u64, decay_steps: u64, cooldown: Cooldown) -> BackboneTrainConfig {
    BackboneTrainConfig { steps, schedule: Schedule::Wsd { decay_steps, cooldown }, ..config(Steps::Isolated) }
}

/// Trains `cfg` from a fresh state, or from the checkpoint bytes `from`,
/// to `stop` in `dir`; returns the last checkpoint.
fn train_to(cfg: &BackboneTrainConfig, dir: &std::path::Path, from: Option<&[u8]>, stop: u64) -> Vec<u8> {
    let path = dir.join("checkpoint.safetensors");
    let (layout, mut state) = match from {
        Some(bytes) => {
            let loaded = load_backbone_checkpoint(bytes).unwrap();
            (loaded.layout, loaded.state)
        }
        None => {
            let layout = BackboneLayout::new(cfg.backbone.clone());
            (layout.clone(), TrainState::initialized(layout.init(cfg.seed), cfg.seed))
        }
    };
    let (stream, valid) = data();
    let mut backend = ReferenceBackend::new(cfg, &layout, &state);
    train_backbone(cfg, &layout, &stream, &valid, &mut state, &mut backend, stop, Some(&path), |_| Ok(())).unwrap();
    fs::read(&path).unwrap()
}

#[test]
fn cosine_configurations_keep_their_form() {
    let cfg = config(Steps::Isolated);
    let json = serde_json::to_value(&cfg).unwrap();
    assert!(json.get("schedule").is_none(), "a cosine run's configuration changed its form");
    assert_eq!(serde_json::from_value::<BackboneTrainConfig>(json).unwrap(), cfg);
    for step in 0..=cfg.steps {
        assert_eq!(cfg.lr_at(step), crate::training::cosine_lr(step, cfg.steps, cfg.warmup_steps, cfg.lr, cfg.min_lr));
    }
}

#[test]
fn warmup_stable_decay_holds_the_peak_and_cools_down() {
    let s = Schedule::Wsd { decay_steps: 4, cooldown: Cooldown::OneMinusSqrt };
    let rates: Vec<f32> = (0..=10).map(|step| s.lr(step, 10, 2, 1.0, 0.0)).collect();
    let expected = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0 - 0.5f32.sqrt(), 1.0 - 0.75f32.sqrt(), 0.0];
    for (got, want) in rates.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "{rates:?}");
    }
    let linear = Schedule::Wsd { decay_steps: 4, cooldown: Cooldown::Linear };
    assert_eq!((linear.lr(7, 10, 2, 1.0, 0.2), linear.lr(10, 10, 2, 1.0, 0.2)), (0.8, 0.2));
    // A stable step's rate does not depend on the run's length.
    assert!((2..6).all(|step| s.lr(step, 10, 2, 1.0, 0.0) == s.lr(step, 1000, 2, 1.0, 0.0)));
    let json = serde_json::to_value(s).unwrap();
    assert_eq!(json, serde_json::json!({"kind": "wsd", "decay_steps": 4, "cooldown": "one_minus_sqrt"}));
    assert!(serde_json::from_value::<Schedule>(serde_json::json!({"kind": "wsd", "decay_steps": 4, "cooldown": "linear", "x": 1})).is_err());
    assert!(wsd(4, 0, Cooldown::Linear).validate().is_err(), "an empty cooldown");
    assert!(wsd(4, 4, Cooldown::Linear).validate().is_err(), "a cooldown that overlaps the warmup");
    assert!(wsd(4, 3, Cooldown::Linear).validate().is_ok());
}

#[test]
fn a_decay_branched_from_a_stable_checkpoint_is_the_run_planned_that_long() {
    let parent = wsd(8, 2, Cooldown::OneMinusSqrt);
    let (long, planned, branched) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let stable = train_to(&parent, long.path(), None, 4);
    let loaded = load_backbone_checkpoint(&stable).unwrap();
    assert_eq!(loaded.state.step, 4);
    let cfg = branch(&parent, 4, 2).unwrap();
    assert_eq!(cfg, wsd(6, 2, Cooldown::OneMinusSqrt));
    let decayed = train_to(&cfg, branched.path(), Some(&stable), 6);
    let straight = train_to(&cfg, planned.path(), None, 6);
    assert!(decayed == straight, "the branch differs from the run planned with its length");
    assert!(branch(&parent, 0, 2).is_err(), "a branch inside the warmup");
    assert!(branch(&parent, 7, 2).is_err(), "a branch inside the parent's cooldown");
    assert!(branch(&config(Steps::Isolated), 2, 1).is_err(), "a branch of a cosine run");
}
