// SPDX-License-Identifier: Apache-2.0
//! The whole backbone on one sequence: RMS-normalized embedding, prelude, hierarchical
//! recursion through the core, coda, tied head and exit gates, with the
//! exact adjoint of the full recursion. Each outer step applies the core
//! `inner` times to the reasoning latent `z` (input `z + y + e`), then once
//! to the answer latent `y` (input `y + z`); the coda and the head read `y`.

use crate::model::slots;
use crate::training::IGNORE_TARGET;

use super::layout::{BackboneLayout, Stage};
use super::objective::{exit_steps, objective, Loss, Objective};
use super::ops::{matmul, normalize, normalize_backward, sigmoid, Normed};
use super::stack::{stack, stack_backward, Ctx, StackTape};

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
    let (e, prelude) = stack(ctx, Stage::Prelude, x0.y.clone());
    let zero = vec![0.0; e.len()];
    let (mut y, mut z) = (zero.clone(), zero);
    let mut outer = Vec::with_capacity(c.recursion.outer);
    for _ in 0..c.recursion.outer {
        let mut z_tapes = Vec::with_capacity(c.recursion.inner);
        for _ in 0..c.recursion.inner {
            let (next, tape) = stack(ctx, Stage::Core, add(&add(&z, &y), &e));
            z = next;
            z_tapes.push(tape);
        }
        let (y_out, y_tape) = stack(ctx, Stage::Core, add(&y, &z));
        let (cv, coda) = stack(ctx, Stage::Coda, y_out.clone());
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
pub(super) fn loss(layout: &BackboneLayout, p64: &[f64], window: &[u32], targets: Option<&[u32]>, scale: f64, weights: Objective) -> Loss {
    let tokens = &window[..window.len() - 1];
    let slots = slots_of(layout, tokens);
    let pass = run(&Ctx { layout, p: p64, slots: &slots }, tokens);
    let lambda: Vec<Vec<f64>> = pass.outer.iter().map(|o| o.lambda.clone()).collect();
    objective(&mut logits(layout, p64, &pass), &lambda, targets.unwrap_or(&window[1..]), scale, weights, false).0
}

/// Logits at each token's inference exit (`tokens × vocab`).
pub fn readout(layout: &BackboneLayout, p: &[f32], tokens: &[u32]) -> Vec<f64> {
    let (p64, slots) = (widen(p), slots_of(layout, tokens));
    let pass = run(&Ctx { layout, p: &p64, slots: &slots }, tokens);
    let all = logits(layout, &p64, &pass);
    let lambda: Vec<Vec<f64>> = pass.outer.iter().map(|o| o.lambda.clone()).collect();
    let v = layout.config.vocab;
    exit_steps(&lambda, layout.config.recursion.halt_threshold).iter().enumerate().flat_map(|(t, &j)| all[j][t * v..(t + 1) * v].to_vec()).collect()
}

/// Forward and backward of one window: the loss and the full gradient of
/// its objective `value`.
pub(super) fn gradient(layout: &BackboneLayout, p64: &[f64], window: &[u32], targets: Option<&[u32]>, scale: f64, weights: Objective) -> (Loss, Vec<f64>) {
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
