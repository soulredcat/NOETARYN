// SPDX-License-Identifier: Apache-2.0
//! GPU evaluation against the CPU scorer: per-document likelihoods to FP32
//! rounding and identical greedy outputs, at the context's edges and across
//! batch splits.

use super::*;
use crate::compute::cpu::reference::ReferenceStepper;
use crate::corpus::tokenizer::{encode, encode_document, BOS};
use crate::evaluation::scoring::{ModelScorer, Scorer, TokenDocs};
use crate::corpus::synth::{chain_trace, chain_with, Example};
use crate::model::{Layout, ModelConfig, Steps};
use crate::training::{train, TokenStream, TrainConfig, TrainState};

const MODEL: ModelConfig = ModelConfig { vocab: 257, ctx: 32, d_model: 32, n_layer: 2, n_head: 2, d_ff: 64, steps: Steps::Shared };

/// A model trained briefly on the CPU, so its logits are far from uniform
/// and greedy choices are not near-ties.
fn trained() -> (Layout, Vec<f32>) {
    trained_on(MODEL, (0..200).map(|i| encode_document(&format!("the cat {} sleeps. the dogs sleep.", i % 7))).collect())
}

fn trained_on(model: ModelConfig, docs: Vec<Vec<u32>>) -> (Layout, Vec<f32>) {
    let cfg = TrainConfig {
        model,
        seed: 5,
        steps: 60,
        batch_sequences: 8,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 5,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 10,
        eval_every: 0,
        checkpoint_every: 0,
        tokenizer: None,
        micro_batch: None,
        validation_sequences: None,
        corpus: None,
        dialogue_base: None, dialogue_packing: None, replay_per_million: None,
    };
    let layout = Layout::new(model);
    let mut state = TrainState::fresh(&layout, cfg.seed);
    train(&cfg, &layout, &TokenStream::pack(docs, 5), &TokenDocs::default(), None, &mut state, &mut ReferenceStepper::new(&cfg, &layout), 2, u64::MAX, None, |_| Ok(())).unwrap();
    (layout, state.params)
}

/// Documents from one token to several windows, around every context edge.
fn documents() -> Vec<Vec<u32>> {
    let text = "the cat 3 sleeps. the dogs sleep. the cat 5 sleeps. ".repeat(4);
    let full = encode_document(&text);
    let ctx = MODEL.ctx;
    [1, 2, 3, 17, ctx - 1, ctx, ctx + 1, ctx + 2, 2 * ctx, 3 * ctx + 7, full.len()].iter().map(|&n| full[..n].to_vec()).collect()
}

fn prompts() -> Vec<Vec<u32>> {
    let ctx = MODEL.ctx;
    let long = std::iter::once(BOS).chain(encode(&"the dogs sleep. the cat 4 s".repeat(3))).collect::<Vec<_>>();
    let mut out: Vec<Vec<u32>> = ["", "the cat ", "the cat 6 sl", "the dogs", "the dogs sleep. the c"].iter().map(|p| std::iter::once(BOS).chain(encode(p)).collect()).collect();
    out.extend([ctx - 5, ctx - 1, ctx, ctx + 1].iter().map(|&n| long[..n].to_vec()));
    out
}

fn engine_or_skip(layout: &Layout, params: &[f32], seqs: Option<usize>) -> Option<InferEngine> {
    let made = match seqs {
        Some(n) => InferEngine::planned(layout, params, 0, |_| n),
        None => InferEngine::new(layout, params, 0, EVALUATION_SHARE),
    };
    made.map_err(|e| eprintln!("SKIPPED: {e}")).ok()
}

#[test]
fn gpu_scores_and_decodes_like_the_cpu_scorer() {
    let _device = device_lock();
    let (layout, params) = trained();
    let (docs, prompts) = (documents(), prompts());
    let mut cpu = ModelScorer { layout: &layout, params: &params };
    let want_bits = cpu.doc_bits(&docs, 4).unwrap();
    let want_text = cpu.greedy(&prompts, 12, 4).unwrap();
    assert!(want_text.iter().any(|t| t.len() > 3), "the model should continue prompts: {want_text:?}");
    // The planned batch, and three sequences per pass (several passes, and
    // decoding passes over a subset of the sequences).
    for seqs in [None, Some(3)] {
        let Some(mut gpu) = engine_or_skip(&layout, &params, seqs) else { return };
        let bits = gpu.doc_bits(&docs, 1).unwrap();
        let mut worst = 0f64;
        for (i, (g, w)) in bits.iter().zip(&want_bits).enumerate() {
            assert_eq!(g.1, w.1, "document {i}: scored tokens");
            let rel = (g.0 - w.0).abs() / w.0.abs().max(1e-12);
            assert!(rel < 1e-5, "document {i} of {} tokens: {} bits vs {} ({rel:.2e})", docs[i].len(), g.0, w.0);
            worst = worst.max(rel);
        }
        let text = gpu.greedy(&prompts, 12, 1).unwrap();
        eprintln!("{seqs:?} sequences per pass: worst relative bits gap {worst:.2e}; {} of {} greedy outputs non-empty", text.iter().filter(|t| !t.is_empty()).count(), text.len());
        assert_eq!(text, want_text, "greedy outputs, {seqs:?} sequences per pass");
        assert_eq!(gpu.greedy(&prompts, 0, 1).unwrap(), vec![Vec::<u32>::new(); prompts.len()]);
        assert!(gpu.doc_bits(&docs, 1).unwrap() == bits, "repeated scoring differs");
    }
}

#[test]
fn untrained_models_of_every_head_width_score_like_the_cpu_scorer() {
    let _device = device_lock();
    for (d_model, n_head) in [(64, 4), (128, 2), (128, 1)] {
        let model = ModelConfig { d_model, n_head, d_ff: 4 * d_model, ..MODEL };
        let layout = Layout::new(model);
        let params = layout.init(9);
        let docs = documents();
        let want = ModelScorer { layout: &layout, params: &params }.doc_bits(&docs, 4).unwrap();
        let Some(mut gpu) = engine_or_skip(&layout, &params, None) else { return };
        for (i, (g, w)) in gpu.doc_bits(&docs, 1).unwrap().iter().zip(&want).enumerate() {
            let rel = (g.0 - w.0).abs() / w.0.abs().max(1e-12);
            assert!(g.1 == w.1 && rel < 1e-5, "head dim {}: document {i}: {g:?} vs {w:?}", model.head_dim());
        }
    }
}

/// Isolated trace steps: chain documents with lookup traces, one past
/// several windows, and their prompts, scored and decoded as the CPU model does.
#[test]
fn isolated_steps_score_and_decode_like_the_cpu_scorer() {
    let _device = device_lock();
    let model = ModelConfig { ctx: 48, steps: Steps::Isolated, ..MODEL };
    let mut rng = crate::support::rng::Rng::new(31);
    let examples: Vec<Example> = (0..300).filter_map(|i| chain_with(&mut rng, 1 + i % 4, &[1 + i % 2])).collect();
    let docs: Vec<Vec<u32>> = examples.iter().map(|e| encode_document(&format!("{}{}", e.prompt, chain_trace(&e.prompt).unwrap()))).collect();
    let (layout, params) = trained_on(model, docs[12..].to_vec());
    let prompts: Vec<Vec<u32>> = examples[..12].iter().map(|e| encode_document(&e.prompt)).collect();
    // The last document joins four, so its windows begin inside traces.
    let mut scored = docs[..12].to_vec();
    scored.push(docs[..4].concat());
    assert!(scored[12].len() > 2 * model.ctx);
    let mut cpu = ModelScorer { layout: &layout, params: &params };
    let (want_bits, want_text) = (cpu.doc_bits(&scored, 4).unwrap(), cpu.greedy(&prompts, 12, 4).unwrap());
    let Some(mut gpu) = engine_or_skip(&layout, &params, Some(5)) else { return };
    for (i, (g, w)) in gpu.doc_bits(&scored, 1).unwrap().iter().zip(&want_bits).enumerate() {
        let rel = (g.0 - w.0).abs() / w.0.abs().max(1e-12);
        assert!(g.1 == w.1 && rel < 1e-5, "document {i}: {g:?} vs {w:?}");
    }
    assert_eq!(gpu.greedy(&prompts, 12, 1).unwrap(), want_text);
    assert!(gpu.extend(&prompts[0], 0).is_err(), "extend serves shared steps only");
}

/// The B1 shape: the vocabulary of tokenizer v2 and a context of 1,024,
/// documents up to past two windows.
#[test]
fn b1_shape_scores_like_the_cpu_scorer() {
    let _device = device_lock();
    let model = ModelConfig { vocab: 32_768, ctx: 1024, d_model: 64, n_layer: 1, n_head: 1, d_ff: 128, steps: Steps::Shared };
    let layout = Layout::new(model);
    let params = layout.init(21);
    let mut rng = crate::support::rng::Rng::new(22);
    let docs: Vec<Vec<u32>> = [2, 1023, 1024, 1025, 2055].iter().map(|&n| (0..n).map(|_| rng.below(32_767) as u32).collect()).collect();
    let want = ModelScorer { layout: &layout, params: &params }.doc_bits(&docs, 4).unwrap();
    let Some(mut gpu) = engine_or_skip(&layout, &params, None) else { return };
    for (i, (g, w)) in gpu.doc_bits(&docs, 1).unwrap().iter().zip(&want).enumerate() {
        let rel = (g.0 - w.0).abs() / w.0.abs().max(1e-12);
        assert!(g.1 == w.1 && rel < 1e-5, "document {i}: {g:?} vs {w:?}");
    }
}

/// One sequence extended a piece at a time reads the logits the CPU model
/// computes for the whole prefix.
#[test]
fn extending_one_sequence_matches_the_cpu_logits() {
    use crate::model::{forward, logits_at, Workspace};
    let _device = device_lock();
    let (layout, params) = trained();
    let seq = encode_document(&"the dogs sleep. the cat 2 sleeps. ".repeat(2))[..MODEL.ctx].to_vec();
    let Ok(mut gpu) = InferEngine::for_prompts(&layout, &params, 0, 1) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    let mut ws = Workspace::new(&MODEL);
    let mut want = vec![0f32; MODEL.vocab];
    let mut pos = 0;
    for end in [1, 9, 10, 23, MODEL.ctx] {
        let got = gpu.extend(&seq[pos..end], pos).unwrap();
        forward(&layout, &params, &mut ws, &seq[..end]);
        logits_at(&layout, &params, &ws, end - 1, &mut want);
        let diff: f64 = got.iter().zip(&want).map(|(&g, &w)| f64::from(g - w).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = want.iter().map(|&w| f64::from(w).powi(2)).sum::<f64>().sqrt();
        assert!(diff / norm < 1e-5, "prefix of {end}: relative logits gap {}", diff / norm);
        pos = end;
    }
    assert!(gpu.extend(&[BOS], MODEL.ctx).is_err(), "past the context");
    assert!(gpu.extend(&[], 3).is_err() && gpu.extend(&[300], 0).is_err());
}

#[test]
fn invalid_inputs_are_refused() {
    let _device = device_lock();
    let layout = Layout::new(MODEL);
    let params = layout.init(1);
    let Some(mut gpu) = engine_or_skip(&layout, &params, None) else { return };
    assert!(gpu.doc_bits(&[vec![BOS, 300]], 1).is_err());
    assert!(gpu.greedy(&[vec![]], 4, 1).is_err());
}
