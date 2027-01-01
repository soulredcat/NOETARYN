// SPDX-License-Identifier: Apache-2.0
//! The mixture's shares under caps, its allotment of windows and exposure
//! ledger, the learning-progress rule, exact checkpoints of its state, and
//! a mixed backbone run that resumes on the same trajectory.

use std::fs;

use super::rule::capped;
use super::*;
use crate::backbone::BackboneLayout;
use crate::model::Steps;
use crate::support::rng::Rng;
use crate::training::backbone::tests::{config, ReferenceBackend};
use crate::training::backbone::{load_backbone_checkpoint, save_mixed_checkpoint, train_backbone_mixed, BackboneTrainConfig};
use crate::training::{Event, TrainState};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// Branches of `sizes` documents of twenty tokens, with three validation
/// documents each.
fn branches(sizes: &[usize]) -> Vec<Branch> {
    let mut rng = Rng::new(7);
    let mut doc = |len: usize| -> Vec<u32> { (0..len).map(|_| rng.below(256) as u32).collect() };
    let mut out = Vec::new();
    for (i, &n) in sizes.iter().enumerate() {
        let train: Vec<Vec<u32>> = (0..n).map(|_| doc(20)).collect();
        let valid = vec![doc(9), doc(17), doc(12)];
        let bytes = valid.iter().map(|d| d.len() as u64).sum();
        out.push(Branch { name: format!("subject=b{i}"), train: TokenStream::pack(train, 5), documents: n, valid: TokenDocs { docs: valid, bytes } });
    }
    out
}

fn mixture(rule: MixtureRule, max_epochs: f64) -> MixtureConfig {
    MixtureConfig { by: vec!["subject".into()], rule, max_epochs }
}

const PROGRESS: MixtureRule = MixtureRule::Progress { rate: 1.0, smoothing: 0.5, floor: 0.2 };

#[test]
fn shares_stay_within_their_caps_in_proportion() {
    let p = capped(&[0.5, 0.25, 0.25], &[0.1, 1.0, 1.0]);
    assert!(close(p[0], 0.1) && close(p[1], 0.45) && close(p[2], 0.45), "{p:?}");
    let p = capped(&[0.9, 0.1, 0.0], &[0.2, 0.3, 0.9]);
    assert!(close(p.iter().sum(), 1.0) && close(p[0], 0.2) && close(p[1], 0.3) && close(p[2], 0.5), "room goes to a branch the rule does not want: {p:?}");
    let p = capped(&[0.5, 0.5], &[0.2, 0.6]);
    assert!(close(p[0], 0.25) && close(p[1], 0.75), "caps that fall short are rescaled: {p:?}");
    assert_eq!(capped(&[0.3, 0.7], &[2.0, 2.0]), vec![0.3, 0.7]);
}

#[test]
fn rules_set_shares_and_the_epoch_cap_bounds_small_branches() {
    let b = branches(&[10, 30, 60]);
    let tokens: Vec<f64> = b.iter().map(|b| b.train.len() as f64).collect();
    let natural = MixtureState::new(&mixture(MixtureRule::Natural, 100.0), &b, 10, 16).unwrap();
    let total: f64 = tokens.iter().sum();
    assert!(natural.weights.iter().zip(&tokens).all(|(w, t)| close(*w, t / total)), "{:?}", natural.weights);
    let equal = MixtureState::new(&mixture(MixtureRule::Stratified, 100.0), &b, 10, 16).unwrap();
    assert!(equal.weights.iter().all(|w| close(*w, 1.0 / 3.0)));
    // 100 windows of 16 predictions: the smallest branch's 2 passes allow a
    // share of 2·200/1,600, and the others share the rest equally.
    let capped = MixtureState::new(&mixture(MixtureRule::Stratified, 2.0), &b, 100, 16).unwrap();
    let cap = 2.0 * tokens[0] / 1600.0;
    assert!(close(capped.weights[0], cap) && close(capped.weights[1], (1.0 - cap) / 2.0), "{:?}", capped.weights);
    assert!(MixtureState::new(&mixture(MixtureRule::Stratified, 1.0), &b, 1000, 16).is_err(), "more windows than one pass over everything");
    let bad = |m: MixtureConfig| MixtureState::new(&m, &b, 10, 16).is_err();
    assert!(bad(MixtureConfig { by: vec![], ..mixture(MixtureRule::Natural, 1.0) }) && bad(mixture(MixtureRule::Natural, 0.0)));
    assert!(bad(mixture(MixtureRule::Progress { rate: 1.0, smoothing: 1.0, floor: 0.1 }, 1.0)) && bad(mixture(MixtureRule::Progress { rate: 1.0, smoothing: 0.5, floor: 0.0 }, 1.0)));
}

#[test]
fn windows_follow_the_shares_and_the_ledger_counts_them() {
    let b = branches(&[10, 30, 60, 0]);
    let mut s = MixtureState::new(&mixture(MixtureRule::Natural, 100.0), &b, 1000, 16).unwrap();
    let mut counts = [0u64; 4];
    for n in 1..=997u64 {
        counts[s.next(16)] += 1;
        for (c, w) in counts.iter().zip(&s.weights) {
            assert!((*c as f64 - n as f64 * w).abs() <= 1.0 + 1e-9, "window {n}: {counts:?}");
        }
    }
    assert_eq!(counts[3], 0, "an empty branch gets no window");
    assert_eq!(s.exposure.iter().map(|e| (e.windows, e.tokens)).collect::<Vec<_>>(), counts.iter().map(|&c| (c, 16 * c)).collect::<Vec<_>>());
    assert_eq!(s.round(), counts);
}

#[test]
fn progress_moves_shares_toward_learning_and_forgetting_with_a_floor() {
    let b = branches(&[40, 40, 40]);
    let m = mixture(PROGRESS, 100.0);
    let mut s = MixtureState::new(&m, &b, 3000, 16).unwrap();
    (0..300).for_each(|_| _ = s.next(16));
    s.update(&m, &[Some(3.0), Some(3.0), Some(3.0)], 2700, 16);
    assert!(s.weights.iter().all(|w| close(*w, 1.0 / 3.0)), "the first evaluation only measures");
    (0..300).for_each(|_| _ = s.next(16));
    // Branch 0 learns fastest, branch 2 forgets, branch 1 stands still.
    s.update(&m, &[Some(2.0), Some(3.0), Some(3.5)], 2400, 16);
    let w = s.weights.clone();
    assert!(w[0] > w[2] && w[2] > w[1] && close(w.iter().sum(), 1.0), "{w:?}");
    for _ in 0..20 {
        (0..100).for_each(|_| _ = s.next(16));
        s.update(&m, &[Some(2.0), Some(2.0), Some(2.0)], 2400, 16);
    }
    assert!(s.weights.iter().all(|&w| w >= 0.2 / 3.0 - 1e-12), "the floor keeps every branch: {:?}", s.weights);
    let record = s.record(7, &[None, None, None], &[1, 1, 2]);
    assert_eq!((record.branches[2].round_share, record.branches[0].best_bits_per_byte), (0.5, Some(2.0)));
}

#[test]
fn the_state_round_trips_exactly() {
    let b = branches(&[10, 30, 60]);
    let m = mixture(PROGRESS, 100.0);
    let mut s = MixtureState::new(&m, &b, 3000, 16).unwrap();
    for v in [[3.1, 2.9, 3.3], [2.7, 2.85, 3.4]] {
        (0..77).for_each(|_| _ = s.next(16));
        s.update(&m, &v.map(Some), 2000, 16);
    }
    let mut back: MixtureState = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(back, s);
    assert!((0..500).all(|_| back.next(16) == s.next(16)));
}

/// Trains a mixed run to `stop_at` from a fresh state or from the
/// checkpoint in `dir`; returns the checkpoint and the mixture records.
fn run(dir: &std::path::Path, stop_at: u64, resume: bool) -> (Vec<u8>, Vec<MixtureRecord>) {
    let cfg = BackboneTrainConfig { mixture: Some(mixture(PROGRESS, 50.0)), eval_every: 1, ..config(Steps::Isolated) };
    let b = branches(&[3, 6, 9]);
    let path = dir.join("checkpoint.safetensors");
    let (layout, mut state, mut mix) = if resume {
        let loaded = load_backbone_checkpoint(&fs::read(&path).unwrap()).unwrap();
        (loaded.layout, loaded.state, loaded.mixture.unwrap())
    } else {
        let layout = BackboneLayout::new(cfg.backbone.clone());
        let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
        (layout, state, MixtureState::new(cfg.mixture.as_ref().unwrap(), &b, cfg.steps * cfg.batch_sequences as u64, cfg.backbone.ctx).unwrap())
    };
    let mut backend = ReferenceBackend::new(&cfg, &layout, &state);
    let mut records = Vec::new();
    let on_event = |e: &Event| {
        if let Event::Mixture(r) = e {
            records.push(r.clone());
        }
        Ok(())
    };
    let summary = train_backbone_mixed(&cfg, &layout, &b, &mut mix, &mut state, &mut backend, stop_at, Some(&path), on_event).unwrap();
    let exposure = summary.exposure.unwrap();
    assert_eq!(exposure.iter().map(|(_, e)| e.windows).sum::<u64>(), stop_at * cfg.batch_sequences as u64);
    assert!(summary.final_valid.unwrap().documents == 9);
    let other = branches(&[3, 6]);
    assert!(train_backbone_mixed(&cfg, &layout, &other, &mut mix, &mut state, &mut backend, stop_at, None, |_| Ok(())).is_err(), "other branches");
    (fs::read(&path).unwrap(), records)
}

#[test]
fn a_mixed_run_resumes_on_the_same_trajectory() {
    let (straight, split) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (whole, records) = run(straight.path(), 4, false);
    run(split.path(), 2, false);
    let (resumed, later) = run(split.path(), 4, true);
    assert!(whole == resumed, "the resumed run's checkpoint differs");
    assert_eq!(records[2..], later[..], "the same decisions after resumption");
    let last = &records[3].branches;
    assert!(last.iter().all(|b| b.valid.as_ref().is_some_and(|v| v.bits_per_byte.is_finite()) && b.best_bits_per_byte.is_some()));
    assert!(last.iter().all(|b| b.exposure.windows > 0), "every branch was trained");
    let plain = load_backbone_checkpoint(&whole).unwrap();
    assert!(plain.mixture.is_some());
    let mut unmixed = plain.config.clone();
    unmixed.mixture = None;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.safetensors");
    assert!(save_mixed_checkpoint(&path, &unmixed, &plain.layout, &plain.state, plain.mixture.as_ref()).is_err());
}
