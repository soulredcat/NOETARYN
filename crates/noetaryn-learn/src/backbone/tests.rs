// SPDX-License-Identifier: Apache-2.0
use super::network::{gradient, loss};
use super::objective::exits;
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
    layout.perturb(&mut p, &mut Rng::new(17), 0.1);
    (layout, p)
}

const WEIGHTS: Objective = Objective { entropy: 0.1, deep_supervision: 0.3 };

#[test]
fn layout_is_aligned_and_plans_alternate_positions() {
    let layout = BackboneLayout::new(config(11, 6, Steps::Shared));
    let mut end = 0usize;
    for t in &layout.tensors {
        assert_eq!(t.offset, end.next_multiple_of(ALIGN), "{} starts at the next aligned offset", t.name);
        end = t.offset + t.len();
    }
    assert_eq!(end, layout.total);
    assert!(layout.parameters() < layout.total, "the padding is not counted");
    let attention: Vec<bool> = layout.stages.iter().flatten().filter(|b| b.mixer == Mixer::Attention).map(|b| b.rope).collect();
    assert_eq!(attention, [true, false], "two attention mixers: RoPE-local, then NoPE-global");
    let single = BackboneConfig { prelude: Pattern::default(), ..config(11, 6, Steps::Shared) };
    assert!(BackboneLayout::new(single).stages.iter().flatten().all(|b| !b.rope), "a single attention mixer is NoPE");
    assert_eq!("GGGA".parse::<Pattern>().unwrap().to_string(), "GGGA");
    assert!("GX".parse::<Pattern>().is_err());
}

#[test]
fn training_flops_count_every_application() {
    let layout = BackboneLayout::new(config(11, 6, Steps::Shared));
    // Per block: AttnRes and norm gains 4d, SwiGLU 3 d d_ff + d_ff (332);
    // either mixer has 520 parameters here; every stage adds its output
    // gain d. Prelude A: 860; core GGA: 2,564; coda G: 860; tied embedding,
    // head norm and exit gate 105.
    assert_eq!(layout.parameters(), 860 + 2_564 + 860 + 105);
    // Mixing per application: RoPE attention reads 2.5 keys (window 3 over
    // ctx 6), NoPE attention 3.5, each over 16 query dimensions; a delta
    // mixer updates 2 heads of 3×4 state.
    let (rope, nope, delta) = (12.0 * 2.5 * 16.0, 12.0 * 3.5 * 16.0, 24.0 * 24.0);
    let (prelude, core, coda) = (6.0 * 860.0 + rope, 6.0 * 2_564.0 + 2.0 * delta + nope, 6.0 * 860.0 + delta);
    // Three outer steps of the core applied inner + 1 = 3 times, the coda
    // and the head.
    let expected = prelude + 3.0 * (3.0 * core + coda + 6.0 * 105.0);
    assert_eq!(layout.train_flops_per_token(), expected);
    assert_eq!(expected, 179_610.0);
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
fn exits_form_a_distribution() {
    assert_eq!(exits(&[0.5, 0.5, 0.9]), vec![0.5, 0.25, 0.25]);
    assert_eq!(exits(&[0.3]), vec![1.0]);
}

/// The exit rule at its extremes, causality, and full depth before the
/// first early exit: tokens that precede every halted token compute
/// exactly what they compute at full depth.
#[test]
fn inference_halts_tokens_causally() {
    let (layout, p) = perturbed(config(40, 12, Steps::Shared));
    let mut rng = Rng::new(4);
    let tokens: Vec<u32> = (0..12).map(|_| rng.below(40) as u32).collect();
    let steps = layout.config.recursion.outer;
    let (v, full) = (layout.config.vocab, infer(&layout, &p, &tokens, 1.0));
    assert!(full.exits.iter().all(|&j| j == steps - 1));
    assert!(infer(&layout, &p, &tokens, 1e-12).exits.iter().all(|&j| j == 0));
    // At full depth, 1 − margin is each token's cumulative exit probability
    // before the last step. A threshold below the largest one, above every
    // earlier token's, halts that token first.
    let before: Vec<f64> = full.margin.iter().map(|m| 1.0 - m).collect();
    let k = (0..12).max_by(|&a, &b| before[a].total_cmp(&before[b])).unwrap();
    assert!(k > 0, "{before:?}");
    let threshold = (before[..k].iter().copied().fold(0.0, f64::max) + before[k]) / 2.0;
    let mid = infer(&layout, &p, &tokens, threshold);
    assert_eq!(mid.exits.iter().position(|&j| j < steps - 1), Some(k), "{:?}", mid.exits);
    assert_eq!(mid.logits[..k * v], full.logits[..k * v]);
    for len in [k + 1, 9, 12] {
        let prefix = infer(&layout, &p, &tokens[..len], threshold);
        assert_eq!((&prefix.logits[..], &prefix.exits[..]), (&mid.logits[..len * v], &mid.exits[..len]));
    }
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

#[test]
fn muon_takes_the_block_matrices_and_adamw_the_rest() {
    let layout = BackboneLayout::new(config(11, 6, Steps::Shared));
    let rules = layout.rules();
    for (t, rule) in layout.tensors.iter().zip(&rules) {
        let leaf = t.name.rsplit('.').next().unwrap();
        let projection = leaf.starts_with("w_") && t.name != "tok_emb";
        match *rule {
            Rule::Muon { rows, cols } => assert!(projection && t.shape == [rows, cols], "{}", t.name),
            Rule::AdamW { decay } => assert!(!projection && decay == (t.name == "tok_emb"), "{}", t.name),
        }
    }
    // Prelude A: 5 projections, core G, G, A: 8 + 8 + 5, coda G: 8, and 3 per block's SwiGLU.
    assert_eq!(rules.iter().filter(|r| matches!(r, Rule::Muon { .. })).count(), 5 + 8 + 8 + 5 + 8 + 3 * 5);
}

/// The quintic map that Newton–Schulz applies to every singular value.
fn quintic(mut s: f64, steps: usize) -> f64 {
    let [a, b, c] = NEWTON_SCHULZ;
    for _ in 0..steps {
        s = a * s + b * s.powi(3) + c * s.powi(5);
    }
    s
}

#[test]
fn newton_schulz_maps_each_singular_value_by_the_quintic() {
    let (rows, cols, scale) = (3, 5, 2.5);
    let mut rng = Rng::new(9);
    let mut q: Vec<f64> = (0..rows * cols).map(|_| rng.normal()).collect();
    for i in 0..rows {
        for j in 0..i {
            let dot: f64 = (0..cols).map(|c| q[i * cols + c] * q[j * cols + c]).sum();
            for c in 0..cols {
                q[i * cols + c] -= dot * q[j * cols + c];
            }
        }
        let norm = (0..cols).map(|c| q[i * cols + c].powi(2)).sum::<f64>().sqrt();
        q[i * cols..(i + 1) * cols].iter_mut().for_each(|v| *v /= norm);
    }
    let m: Vec<f64> = q.iter().map(|v| v * scale).collect();
    let sigma = quintic(scale / (scale * (rows as f64).sqrt() + 1e-7), 5);
    let wide = newton_schulz(&m, rows, cols, 5);
    for (o, qi) in wide.iter().zip(&q) {
        assert!((o - sigma * qi).abs() < 1e-12);
    }
    let tall_input: Vec<f64> = (0..rows * cols).map(|i| m[(i % rows) * cols + i / rows]).collect();
    let tall = newton_schulz(&tall_input, cols, rows, 5);
    for (i, o) in tall.iter().enumerate() {
        assert!((o - wide[(i % rows) * cols + i / rows]).abs() < 1e-12);
    }
}

#[test]
fn hybrid_update_applies_muon_and_adamw_with_decay() {
    let layout = BackboneLayout::new(config(11, 6, Steps::Shared));
    let mut rng = Rng::new(4);
    let grad: Vec<f32> = (0..layout.total).map(|_| rng.normal() as f32).collect();
    let mut state = crate::training::TrainState::initialized(layout.init(2), 2);
    let before = state.params.clone();
    let cfg = Hybrid { grad_clip: 1e9, ..Hybrid::default() };
    let norm = update(&cfg, &layout, &grad, &mut state, 0.01);
    assert!((norm - grad.iter().map(|&g| f64::from(g).powi(2)).sum::<f64>().sqrt()).abs() < 1e-9);
    for (t, rule) in layout.tensors.iter().zip(layout.rules()) {
        let span = t.offset..t.offset + t.len();
        let (p0, p1, g) = (&before[span.clone()], &state.params[span.clone()], &grad[span]);
        match rule {
            Rule::Muon { rows, cols } => {
                let g64: Vec<f64> = g.iter().map(|&v| f64::from(v) * (1.0 + 0.95)).collect();
                let o = newton_schulz(&g64, rows, cols, 5);
                let scale = 0.2 * (rows.max(cols) as f64).sqrt();
                for i in 0..p0.len() {
                    let w = f64::from(p0[i]);
                    let expected = w - 0.01 * (scale * o[i] + 0.1 * w);
                    assert!((f64::from(p1[i]) - expected).abs() < 1e-6, "{}", t.name);
                }
            }
            Rule::AdamW { decay } => {
                for i in 0..p0.len() {
                    let w = f64::from(p0[i]);
                    let expected = w - 0.01 * (f64::from(g[i].signum()) + if decay { 0.1 * w } else { 0.0 });
                    assert!((f64::from(p1[i]) - expected).abs() < 1e-5, "{}", t.name);
                }
            }
        }
    }
}

/// The encoder's features are the mean of the rows the tied head reads at
/// each token's exit, over every window of a long document.
#[test]
fn document_features_pool_the_exit_rows_of_every_window() {
    let (layout, p) = perturbed(config(40, 12, Steps::Shared));
    let (d, v) = (layout.config.d_model, layout.config.vocab);
    let mut rng = Rng::new(9);
    let tokens: Vec<u32> = (0..30).map(|_| rng.below(40) as u32).collect();
    let short = infer(&layout, &p, &tokens[..12], 0.7);
    let emb = |tok: usize, i: usize| f64::from(p[layout.tok + tok * d + i]);
    for t in 0..12 {
        for tok in 0..v {
            let logit: f64 = (0..d).map(|i| short.hidden[t * d + i] * emb(tok, i)).sum();
            assert!((logit - short.logits[t * v + tok]).abs() < 1e-9, "the head reads the hidden row");
        }
    }
    let mean = |rows: &[f64], n: usize| -> Vec<f64> { (0..d).map(|i| (0..n).map(|t| rows[t * d + i]).sum::<f64>() / n as f64).collect() };
    assert_eq!(document_features(&layout, &p, &tokens[..12], 0.7), mean(&short.hidden, 12));
    let windows: Vec<Inference> = tokens.chunks(12).map(|w| infer(&layout, &p, w, 0.7)).collect();
    let all: Vec<f64> = windows.iter().flat_map(|w| w.hidden.iter().copied()).collect();
    let pooled = document_features(&layout, &p, &tokens, 0.7);
    assert!(pooled.iter().zip(mean(&all, 30)).all(|(a, b)| (a - b).abs() < 1e-12) && pooled.len() == d);
    assert_ne!(pooled, document_features(&layout, &p, &tokens[..29], 0.7));
}

/// The encoder arm of subject placement: the backbone's document features
/// train the per-subject classifiers and descend a subject tree along valid
/// paths, the same for the same features. How well they place is a property
/// of a trained backbone, measured by the placement gate.
#[test]
fn the_backbone_read_as_an_encoder_feeds_the_placer() {
    use noetaryn_place::{category_name, dense, Features, LabelRule, Linear, LinearConfig, Subject, SubjectTree, FORMAT};
    let (layout, p) = perturbed(config(40, 12, Steps::Shared));
    let subject = |id: &str, parent: Option<&str>| Subject { id: id.into(), parent: parent.map(Into::into), categories: vec![category_name(id).unwrap()] };
    let subjects = vec![subject("physics", None), subject("quantum", Some("physics")), subject("chemistry", None)];
    let tree = SubjectTree { format: FORMAT.into(), id: "encoder-arm".into(), rule: LabelRule { hops: 1, majority: [2, 3] }, subjects };
    let h = tree.hierarchy().unwrap();
    let mut rng = Rng::new(21);
    let docs: Vec<(Vec<(u32, f32)>, usize)> = (0..30).map(|i| {
        let tokens: Vec<u32> = (0..20).map(|_| (1 + (i % 3) * 13) as u32 + rng.below(12) as u32).collect();
        (dense(&document_features(&layout, &p, &tokens, 0.7)), [1, 0, 2][i % 3])
    }).collect();
    let features = Features::Encoder { checkpoint_sha256: noetaryn_store::Digest::of(b"checkpoint"), width: 8, threshold_per_mille: 700 };
    let config = LinearConfig { features, epochs: 4, rate_per_million: 500_000, seed: 5 };
    let labeled: Vec<(&[(u32, f32)], usize)> = docs.iter().map(|(x, g)| (x.as_slice(), *g)).collect();
    let placer = Linear::fit_features(&h, config.clone(), &labeled).unwrap();
    assert_eq!(placer, Linear::fit_features(&h, config, &labeled).unwrap());
    for (x, _) in &docs {
        let path = placer.descend(x).unwrap();
        assert!(path.windows(2).all(|w| h.parent[w[1].0] == Some(w[0].0)) && path.first().is_none_or(|f| h.parent[f.0].is_none()), "{path:?}");
    }
    assert!(placer.config.features_of("text").is_err(), "an encoder placer reads features, not text");
    assert!(placer.descend(&[(8, 1.0)]).is_err(), "a feature outside the width");
}

#[test]
fn conditioning_measures_every_tensor_and_readout() {
    let (layout, p) = perturbed(config(11, 6, Steps::Shared));
    let mut rng = Rng::new(3);
    let mut windows: Vec<Vec<u32>> = (0..4).map(|_| (0..7).map(|_| rng.below(11) as u32).collect()).collect();
    let others = windows.split_off(2);
    let measure = |roundoff: f64, group: Option<&str>| {
        let draw = Perturbation { roundoff, group, draws: 2, seed: 1 };
        conditioning(&layout, &p, &windows, &sensitivity(&layout, &p, (&windows, &others), WEIGHTS, draw, 2), draw, 2)
    };
    let still = measure(0.0, None);
    assert_eq!((still.objective, still.max_gradient), (0.0, 0.0), "no roundoff moves nothing");
    // The same draws, scaled: in the linear regime the gradient moves in
    // proportion to the roundoff.
    let (small, large) = (measure(1e-9, None), measure(1e-8, None));
    let ratio = large.max_gradient / small.max_gradient;
    assert!(small.max_gradient > 0.0 && (9.9..10.1).contains(&ratio), "{ratio}");
    assert_eq!((large.tensors.len(), large.sampling.len()), (layout.tensors.len(), layout.tensors.len()));
    assert!(large.sampling == still.sampling && large.sampling.iter().any(|s| s.1 > 0.0), "other windows move the gradient, whatever the roundoff");
    // The first block's depth mixture has one source, so no gradient.
    assert_eq!(large.sampling.iter().find(|s| s.0 == "prelude.0.mix.res.w").map(|s| s.1), Some(0.0));
    assert!(large.noise_ratio > 0.0 && (9.9..10.1).contains(&(large.noise_ratio / small.noise_ratio)), "the ratio scales with the roundoff");
    // Each outer step applies the core's two delta mixers three times and
    // the coda's once: 21 applications of 6 rows and 2 heads per window.
    let census = &large.readouts;
    assert_eq!(census.readouts, 2 * 21 * 6 * 2);
    assert!(census.below.windows(2).all(|w| w[0] <= w[1]) && census.min_rms <= census.median_rms, "{census:?}");
    let attention = measure(1e-8, Some(".attn."));
    let expected: usize = layout.tensors.iter().filter(|t| t.name.contains(".attn.")).map(|t| t.len()).sum();
    assert_eq!(attention.perturbed_parameters, expected);
    assert!(expected > 0 && expected < large.perturbed_parameters);
}
