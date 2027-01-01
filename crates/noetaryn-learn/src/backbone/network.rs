// SPDX-License-Identifier: Apache-2.0
//! The whole backbone on one sequence: RMS-normalized embedding, prelude, hierarchical
//! recursion through the core, coda, tied head and exit gates, with the
//! exact adjoint of the full recursion. Each outer step applies the core
//! `inner` times to the reasoning latent `z` (input `z + y + e`), then once
//! to the answer latent `y` (input `y + z`); the coda and the head read `y`.

use crate::model::slots;
use crate::training::IGNORE_TARGET;

use super::layout::{BackboneLayout, Stage};
use super::objective::{objective, Loss, Objective};
use super::ops::{matmul, normalize, normalize_backward, sigmoid, Normed};
use super::stack::{stack, stack_backward, Ctx, Freeze, StackTape};

struct Outer {
    z: Vec<StackTape>,
    y: StackTape,
    y_out: Vec<f64>,
    coda: StackTape,
    c: Vec<f64>,
    head: Normed,
    yk: Normed,
    lambda: Vec<f64>,
}

struct Pass {
    x0: Normed,
    prelude: StackTape,
    outer: Vec<Outer>,
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn accumulate(acc: &mut [f64], x: &[f64]) {
    for (a, v) in acc.iter_mut().zip(x) {
        *a += v;
    }
}

fn run(ctx: &Ctx<'_>, tokens: &[u32]) -> Pass {
    let (layout, p) = (ctx.layout, ctx.p);
    let c = &layout.config;
    let d = c.d_model;
    let rows: Vec<f64> = tokens.iter().flat_map(|&t| p[layout.tok + t as usize * d..][..d].iter().copied()).collect();
    let x0 = normalize(&rows, None, d, true);
    let (e, prelude) = stack(ctx, Stage::Prelude, x0.y.clone(), None);
    let zero = vec![0.0; e.len()];
    let (mut y, mut z) = (zero.clone(), zero);
    let mut outer = Vec::with_capacity(c.recursion.outer);
    for _ in 0..c.recursion.outer {
        let mut z_tapes = Vec::with_capacity(c.recursion.inner);
        for _ in 0..c.recursion.inner {
            let (next, tape) = stack(ctx, Stage::Core, add(&add(&z, &y), &e), None);
            z = next;
            z_tapes.push(tape);
        }
        let (y_out, y_tape) = stack(ctx, Stage::Core, add(&y, &z), None);
        let (cv, coda) = stack(ctx, Stage::Coda, y_out.clone(), None);
        let head = normalize(&cv, Some(&p[layout.head_norm..][..d]), d, true);
        let yk = normalize(&y_out, None, d, true);
        let lambda = yk.y.chunks_exact(d).map(|r| sigmoid(r.iter().zip(&p[layout.halt_w..][..d]).map(|(a, b)| a * b).sum::<f64>() + p[layout.halt_b])).collect();
        y = y_out.clone();
        outer.push(Outer { z: z_tapes, y: y_tape, y_out, coda, c: cv, head, yk, lambda });
    }
    Pass { x0, prelude, outer }
}

/// Logits of every outer step (`rows × vocab` each), from the tied head.
fn logits(layout: &BackboneLayout, p: &[f64], pass: &Pass) -> Vec<Vec<f64>> {
    let (v, d) = (layout.config.vocab, layout.config.d_model);
    let emb_t: Vec<f64> = (0..d).flat_map(|j| (0..v).map(move |t| (t, j))).map(|(t, j)| p[layout.tok + t * d + j]).collect();
    pass.outer.iter().map(|o| matmul(&o.head.y, &emb_t, o.head.y.len() / d, d, v)).collect()
}

fn slots_of(layout: &BackboneLayout, tokens: &[u32]) -> Vec<crate::model::Slot> {
    assert!(!tokens.is_empty() && tokens.len() <= layout.config.ctx, "sequence length {} outside 1..={}", tokens.len(), layout.config.ctx);
    slots(layout.config.steps, tokens)
}

fn widen(p: &[f32]) -> Vec<f64> {
    p.iter().map(|&v| f64::from(v)).collect()
}

/// Loss of one window (predicts `window[t+1]` from `window[..=t]`) under
/// `weights`, without gradients.
pub(crate) fn loss(layout: &BackboneLayout, p64: &[f64], window: &[u32], targets: Option<&[u32]>, scale: f64, weights: Objective) -> Loss {
    let tokens = &window[..window.len() - 1];
    let slots = slots_of(layout, tokens);
    let pass = run(&Ctx { layout, p: p64, slots: &slots }, tokens);
    let lambda: Vec<Vec<f64>> = pass.outer.iter().map(|o| o.lambda.clone()).collect();
    objective(&mut logits(layout, p64, &pass), &lambda, targets.unwrap_or(&window[1..]), scale, weights, false).0
}

/// The mean square of every Gated DeltaNet-2 readout of a pass over
/// `tokens`, before its output normalization, in the order of the pass.
pub(crate) fn readout_squares(layout: &BackboneLayout, p64: &[f64], tokens: &[u32]) -> Vec<f64> {
    let slots = slots_of(layout, tokens);
    let pass = run(&Ctx { layout, p: p64, slots: &slots }, tokens);
    let vd = layout.config.delta.value_dim;
    let tapes = std::iter::once(&pass.prelude).chain(pass.outer.iter().flat_map(|o| o.z.iter().chain([&o.y, &o.coda])));
    tapes.flat_map(|t| t.readout_squares(vd)).collect()
}

/// Inference of one sequence under the exit rule.
#[derive(Debug, Clone, PartialEq)]
pub struct Inference {
    /// Logits of each token at its exit step (`tokens × vocab`).
    pub logits: Vec<f64>,
    /// The outer step at which each token exits.
    pub exits: Vec<usize>,
    /// Per token, the smallest distance of its cumulative exit probability
    /// from the threshold over the steps before the last at which it
    /// decided (the last step exits unconditionally): how close its exit
    /// came to another step.
    pub margin: Vec<f64>,
    /// The normalized row the tied head reads at each token's exit step
    /// (`tokens × d_model`): the token's final representation.
    pub hidden: Vec<f64>,
}

/// Inference of `tokens`: each token exits at the first outer step whose
/// cumulative exit probability reaches `threshold` (the last step at the
/// latest). From then on it repeats that step: in every later outer step
/// the input of each of its sublayers is the one of its exit step, and its
/// outputs are discarded, so later tokens read its final keys, values and
/// recurrent contributions. A threshold of 1 runs every token to full depth.
pub fn infer(layout: &BackboneLayout, p: &[f32], tokens: &[u32], threshold: f64) -> Inference {
    let (p64, slots) = (widen(p), slots_of(layout, tokens));
    let ctx = Ctx { layout, p: &p64, slots: &slots };
    let (c, rows) = (&layout.config, tokens.len());
    let (d, v, steps) = (c.d_model, c.vocab, c.recursion.outer);
    let emb: Vec<f64> = tokens.iter().flat_map(|&t| p64[layout.tok + t as usize * d..][..d].iter().copied()).collect();
    let (e, _) = stack(&ctx, Stage::Prelude, normalize(&emb, None, d, true).y, None);
    let emb_t: Vec<f64> = (0..d).flat_map(|j| (0..v).map(move |t| (t, j))).map(|(t, j)| p64[layout.tok + t * d + j]).collect();
    let (mut y, mut z) = (vec![0.0; rows * d], vec![0.0; rows * d]);
    let mut out = Inference { logits: vec![0.0; rows * v], exits: vec![steps - 1; rows], margin: vec![f64::INFINITY; rows], hidden: vec![0.0; rows * d] };
    let (mut halted, mut rest, mut cumulative) = (vec![false; rows], vec![1.0; rows], vec![0.0; rows]);
    // Per application of an outer step (z_0..z_{n-1}, y, coda), the sublayer inputs halted tokens repeat.
    let mut held: Vec<Vec<Vec<f64>>> = Vec::new();
    for j in 0..steps {
        let freeze = |app: usize| held.get(app).map(|inputs| Freeze { halted: &halted, inputs });
        let mut tapes = Vec::with_capacity(c.recursion.inner + 2);
        for app in 0..c.recursion.inner {
            let (next, tape) = stack(&ctx, Stage::Core, add(&add(&z, &y), &e), freeze(app).as_ref());
            z = next;
            tapes.push(tape);
        }
        let (y_out, tape) = stack(&ctx, Stage::Core, add(&y, &z), freeze(c.recursion.inner).as_ref());
        tapes.push(tape);
        let (cv, tape) = stack(&ctx, Stage::Coda, y_out.clone(), freeze(c.recursion.inner + 1).as_ref());
        tapes.push(tape);
        let head = normalize(&cv, Some(&p64[layout.head_norm..][..d]), d, true);
        let yk = normalize(&y_out, None, d, true);
        let active: Vec<usize> = (0..rows).filter(|&t| !halted[t]).collect();
        let last = j + 1 == steps;
        for &t in &active {
            let lambda = sigmoid(yk.y[t * d..][..d].iter().zip(&p64[layout.halt_w..][..d]).map(|(a, b)| a * b).sum::<f64>() + p64[layout.halt_b]);
            cumulative[t] += if last { rest[t] } else { rest[t] * lambda };
            rest[t] *= 1.0 - lambda;
            if !last {
                out.margin[t] = out.margin[t].min((cumulative[t] - threshold).abs());
            }
            if cumulative[t] >= threshold || last {
                out.exits[t] = j;
                let row = &head.y[t * d..][..d];
                out.hidden[t * d..][..d].copy_from_slice(row);
                for (tok, logit) in out.logits[t * v..][..v].iter_mut().enumerate() {
                    *logit = (0..d).map(|i| row[i] * emb_t[i * v + tok]).sum();
                }
            }
        }
        if held.is_empty() {
            held = tapes.iter().map(|tape| tape.inputs().map(<[f64]>::to_vec).collect()).collect();
        } else {
            for (store, tape) in held.iter_mut().zip(&tapes) {
                for (rows_held, input) in store.iter_mut().zip(tape.inputs()) {
                    for &t in &active {
                        rows_held[t * d..][..d].copy_from_slice(&input[t * d..][..d]);
                    }
                }
            }
        }
        for &t in &active {
            halted[t] = out.exits[t] == j;
        }
        y = y_out;
    }
    out
}

/// The features of a document for the placer (the backbone read as an
/// encoder): the mean, over its tokens, of their final representations
/// ([`Inference::hidden`]) under the exit rule at `threshold`. A document
/// longer than the context is read in consecutive windows of the context,
/// each inferred on its own, and its mean is taken over every token of
/// every window; nothing is computed for padding.
pub fn document_features(layout: &BackboneLayout, p: &[f32], tokens: &[u32], threshold: f64) -> Vec<f64> {
    let d = layout.config.d_model;
    let mut sum = vec![0.0; d];
    for window in tokens.chunks(layout.config.ctx) {
        for row in infer(layout, p, window, threshold).hidden.chunks_exact(d) {
            accumulate(&mut sum, row);
        }
    }
    sum.iter().map(|s| s / tokens.len().max(1) as f64).collect()
}

/// Forward and backward of one window: the loss and the full gradient of
/// its objective `value`.
pub(crate) fn gradient(layout: &BackboneLayout, p64: &[f64], window: &[u32], targets: Option<&[u32]>, scale: f64, weights: Objective) -> (Loss, Vec<f64>) {
    let tokens = &window[..window.len() - 1];
    let targets = targets.unwrap_or(&window[1..]);
    let slots = slots_of(layout, tokens);
    let ctx = Ctx { layout, p: p64, slots: &slots };
    let pass = run(&ctx, tokens);
    let mut dlogits = logits(layout, p64, &pass);
    let lambda: Vec<Vec<f64>> = pass.outer.iter().map(|o| o.lambda.clone()).collect();
    let (loss, dlambda) = objective(&mut dlogits, &lambda, targets, scale, weights, true);
    let (d, v) = (layout.config.d_model, layout.config.vocab);
    let rows = tokens.len();
    let mut g64 = vec![0.0; layout.total];
    let (mut dy, mut dz, mut de) = (vec![0.0; rows * d], vec![0.0; rows * d], vec![0.0; rows * d]);
    for (j, o) in pass.outer.iter().enumerate().rev() {
        let mut dhn = vec![0.0; rows * d];
        for t in (0..rows).filter(|&t| targets[t] != IGNORE_TARGET) {
            for tok in 0..v {
                let k = dlogits[j][t * v + tok];
                for e in 0..d {
                    dhn[t * d + e] += k * p64[layout.tok + tok * d + e];
                    g64[layout.tok + tok * d + e] += k * o.head.y[t * d + e];
                }
            }
        }
        let mut dc = vec![0.0; rows * d];
        let (head_g, head_off) = (&p64[layout.head_norm..][..d], layout.head_norm);
        normalize_backward(&dhn, &o.c, &o.head, Some(head_g), d, true, &mut dc, Some(&mut g64[head_off..][..d]));
        let mut dyj = stack_backward(&ctx, &o.coda, &dc, &mut g64);
        let mut dyk = vec![0.0; rows * d];
        for t in 0..rows {
            let dzh = dlambda[j][t] * o.lambda[t] * (1.0 - o.lambda[t]);
            g64[layout.halt_b] += dzh;
            for e in 0..d {
                g64[layout.halt_w + e] += dzh * o.yk.y[t * d + e];
                dyk[t * d + e] = dzh * p64[layout.halt_w + e];
            }
        }
        normalize_backward(&dyk, &o.y_out, &o.yk, None, d, true, &mut dyj, None);
        accumulate(&mut dy, &dyj);
        let din = stack_backward(&ctx, &o.y, &dy, &mut g64);
        dy.copy_from_slice(&din);
        accumulate(&mut dz, &din);
        for tape in o.z.iter().rev() {
            let din = stack_backward(&ctx, tape, &dz, &mut g64);
            dz.copy_from_slice(&din);
            accumulate(&mut dy, &din);
            accumulate(&mut de, &din);
        }
    }
    let dx0 = stack_backward(&ctx, &pass.prelude, &de, &mut g64);
    let rows: Vec<f64> = tokens.iter().flat_map(|&t| p64[layout.tok + t as usize * d..][..d].iter().copied()).collect();
    let mut drows = vec![0.0; rows.len()];
    normalize_backward(&dx0, &rows, &pass.x0, None, d, true, &mut drows, None);
    for (t, &tok) in tokens.iter().enumerate() {
        accumulate(&mut g64[layout.tok + tok as usize * d..][..d], &drows[t * d..(t + 1) * d]);
    }
    (loss, g64)
}
