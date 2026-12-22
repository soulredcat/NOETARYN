// SPDX-License-Identifier: Apache-2.0
use super::network::{gradient, loss};
use super::objective::{exit_steps, exits};
use super::*;
use crate::model::Steps;
use crate::support::rng::Rng;

/// Every component: a RoPE attention mixer in the prelude, recurrent and
/// NoPE attention mixers in the core, a recurrent coda, and a recursion of
/// three outer steps with two inner steps each.
fn config(vocab: usize, ctx: usize, steps: Steps) -> BackboneConfig {
    BackboneConfig {
        vocab,
        ctx,
        d_model: 8,
        prelude: "A".parse().unwrap(),
        core: "GGA".parse().unwrap(),
        coda: "G".parse().unwrap(),
        attention: AttentionShape { heads: 4, kv_heads: 2, head_dim: 4, window: 3, rope_base: 10_000.0 },
        delta: DeltaShape { heads: 2, key_dim: 3, value_dim: 4, conv: 3 },
        d_ff: 12,
        recursion: Recursion { inner: 2, outer: 3, halt_threshold: 0.5 },
        steps,
    }
}

/// Initialization plus noise, so every path carries gradient. Larger
/// noise makes the deep recursion so sharp that central differences stop
/// converging at any usable step; at 0.1 their error falls a hundredfold
/// per tenfold smaller step, as second-order differences should.
fn perturbed(config: BackboneConfig) -> (BackboneLayout, Vec<f32>) {
    let layout = BackboneLayout::new(config);
    let mut p = layout.init(5);
    let mut rng = Rng::new(17);
    for v in p.iter_mut() {
        *v += (rng.normal() * 0.1) as f32;
    }
    (layout, p)
}

const WEIGHTS: Objective = Objective { entropy: 0.1, deep_supervision: 0.3 };

#[test]
fn layout_is_contiguous_and_plans_alternate_positions() {
    let layout = BackboneLayout::new(config(11, 6, Steps::Shared));
    let mut end = 0;
    for t in &layout.tensors {
        assert_eq!(t.offset, end, "{}", t.name);
        end += t.len();
    }
    assert_eq!(end, layout.total);
    let attention: Vec<bool> = layout.stages.iter().flatten().filter(|b| b.mixer == Mixer::Attention).map(|b| b.rope).collect();
    assert_eq!(attention, [true, false], "two attention mixers: RoPE-local, then NoPE-global");
    let single = BackboneConfig { prelude: Pattern::default(), ..config(11, 6, Steps::Shared) };
    assert!(BackboneLayout::new(single).stages.iter().flatten().all(|b| !b.rope), "a single attention mixer is NoPE");
    assert_eq!("GGGA".parse::<Pattern>().unwrap().to_string(), "GGGA");
    assert!("GX".parse::<Pattern>().is_err());
}

#[test]
fn gradient_matches_finite_differences_for_every_tensor() {
    let (layout, p) = perturbed(config(11, 6, Steps::Shared));
    let mut rng = Rng::new(3);
    let window: Vec<u32> = (0..7).map(|_| rng.below(11) as u32).collect();
    let report = gradient_check(&layout, &p, &window, WEIGHTS, 4, 1e-6, 1, 4);
    let worst: Vec<&TensorCheck> = report.tensors.iter().filter(|t| t.max_ratio > 1.0).collect();
    assert!(report.passed && worst.is_empty(), "tensors outside tolerance: {worst:#?}");
    assert!(report.tensors.iter().all(|t| t.probes > 0));
    assert_eq!(report.tensors.len(), layout.tensors.len());
}

#[test]
fn ignored_targets_carry_no_loss() {
    let (layout, p) = perturbed(config(11, 6, Steps::Shared));
    let window = [1, 2, 3, 4, 5, 6, 7];
    let targets = [2, crate::training::IGNORE_TARGET, 4, crate::training::IGNORE_TARGET, 6, 7];
    let p: Vec<f64> = p.iter().map(|&v| f64::from(v)).collect();
    let value = loss(&layout, &p, &window, Some(&targets), 1.0, WEIGHTS);
    assert_eq!(value.count, 4);
    let (fb, _) = gradient(&layout, &p, &window, Some(&targets), 1.0, WEIGHTS);
    assert_eq!((fb.value, fb.nll, fb.count), (value.value, value.nll, value.count));
}

#[test]
fn isolated_steps_are_invariant_to_earlier_steps() {
    let (layout, p) = perturbed(config(257, 12, Steps::Isolated));
    assert_eq!(step_invariance(&layout, &p), Ok(true));
    let (shared, ps) = perturbed(config(257, 12, Steps::Shared));
    assert!(step_invariance(&shared, &ps).is_err());
}

#[test]
fn exits_form_a_distribution_and_inference_exits_at_the_threshold() {
    let p = exits(&[0.5, 0.5, 0.9]);
    assert_eq!(p, vec![0.5, 0.25, 0.25]);
    assert_eq!(exit_steps(&[vec![0.2, 0.6], vec![0.5, 0.5], vec![0.0, 0.0]], 0.5), vec![1, 0]);
    let single = exits(&[0.3]);
    assert_eq!(single, vec![1.0]);
}

#[test]
fn validation_rejects_inconsistent_shapes() {
    let ok = config(11, 6, Steps::Shared);
    assert_eq!(ok.validate(), Ok(()));
    let mut bad = ok.clone();
    bad.attention.kv_heads = 3;
    assert!(bad.validate().is_err());
    let mut bad = ok.clone();
    bad.core = Pattern::default();
    assert!(bad.validate().is_err());
    let mut bad = ok;
    bad.recursion.halt_threshold = 0.0;
    assert!(bad.validate().is_err());
}
