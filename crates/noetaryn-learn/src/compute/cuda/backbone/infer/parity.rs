// SPDX-License-Identifier: Apache-2.0
//! Device inference against the reference inference
//! ([`crate::backbone::infer`]) on a batch of windows of random tokens
//! (with planted traces under isolated steps).
//!
//! Every decision is judged against the reference's own sensitivity to FP32
//! roundoff of the parameters, as in the engine's parity check
//! (BACKBONE.md, "Engine qualification"): `MARGIN` times the largest change
//! over the perturbed references, and at least [`AMBIGUOUS`].
//! - Exits are discrete: a row whose exit margin is within that bound may
//!   exit elsewhere in FP32, and every later row of its window then reads
//!   other states. Such rows and their successors are counted, not compared.
//! - On the other rows the exits must match and each NLL must agree within
//!   its sensitivity.
//! - The arg max must match wherever the gap between the top two logits
//!   exceeds the gap's own bound; closer rows are counted as ties.
//!
//! At initialization the halting head sits exactly at the threshold, so no
//! exit is decisive and nothing is compared (`compared` is zero).

use std::io;

use serde::Serialize;

use crate::backbone::{infer, BackboneLayout, Inference};
use crate::compute::cuda::backbone::check::{windows, FLOOR, MARGIN, PERTURBATIONS, ROUNDOFF};
use crate::support::rng::Rng;

use super::BackboneInference;

/// Distance from a decision boundary below which FP32 may decide otherwise.
const AMBIGUOUS: f64 = 1e-4;

#[derive(Debug, Clone, Serialize)]
pub struct InferParity {
    pub rows: usize,
    /// Rows not compared: an ambiguous exit decision and every later row of its window.
    pub ambiguous: usize,
    /// Rows whose exits, NLL and arg max were compared.
    pub compared: usize,
    /// Compared rows whose top two logits are within the gap's bound.
    pub ties: usize,
    pub exit_mismatches: usize,
    pub argmax_mismatches: usize,
    pub max_nll_error: f64,
    pub max_ratio: f64,
    /// Mean outer steps run per compared row under the exit rule.
    pub mean_depth: f64,
    pub passed: bool,
}

/// The arg max of token `t`'s logits and its gap to the runner-up.
fn top(inference: &Inference, t: usize, vocab: usize) -> (usize, f64) {
    let row = &inference.logits[t * vocab..][..vocab];
    let top = (0..vocab).fold(0, |b, i| if row[i] > row[b] { i } else { b });
    let second = (0..vocab).filter(|&i| i != top).map(|i| row[i]).fold(f64::NEG_INFINITY, f64::max);
    (top, row[top] - second)
}

/// `MARGIN` times the largest change of `value` over the perturbed
/// references, at least [`AMBIGUOUS`].
fn bound(want: f64, shifted: &[Inference], value: impl Fn(&Inference) -> f64) -> f64 {
    AMBIGUOUS.max(MARGIN * shifted.iter().map(|i| (value(i) - want).abs()).fold(0.0, f64::max))
}

fn nll(inference: &Inference, window: &[u32], t: usize, vocab: usize) -> f64 {
    let row = &inference.logits[t * vocab..][..vocab];
    let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    row.iter().map(|z| (z - m).exp()).sum::<f64>().ln() + m - row[window[t + 1] as usize]
}

/// Runs `seqs` windows of `layout` through the reference and device
/// inference of `params` on CUDA device `device`.
pub fn infer_parity(layout: &BackboneLayout, params: &[f32], device: usize, seqs: usize, seed: u64) -> io::Result<InferParity> {
    let c = &layout.config;
    let (ctx, vocab, tau) = (c.ctx, c.vocab, c.recursion.halt_threshold);
    let mut rng = Rng::stream(seed, "infer-parity");
    let windows = windows(layout, seqs, &mut rng);
    let moved: Vec<Vec<f32>> = (0..PERTURBATIONS).map(|_| params.iter().map(|&v| (f64::from(v) * (1.0 + ROUNDOFF * rng.normal())) as f32).collect()).collect();
    let got = BackboneInference::new(device, layout, params, seqs)?.readout(&windows, &windows.iter().flat_map(|w| w[1..].iter().copied()).collect::<Vec<_>>())?;
    let mut report = InferParity { rows: seqs * ctx, ambiguous: 0, compared: 0, ties: 0, exit_mismatches: 0, argmax_mismatches: 0, max_nll_error: 0.0, max_ratio: 0.0, mean_depth: 0.0, passed: false };
    for (s, w) in windows.iter().enumerate() {
        let want = infer(layout, params, &w[..ctx], tau);
        let shifted: Vec<Inference> = moved.iter().map(|p| infer(layout, p, &w[..ctx], tau)).collect();
        let first = (0..ctx).find(|&t| want.margin[t] <= bound(want.margin[t], &shifted, |i| i.margin[t])).unwrap_or(ctx);
        report.ambiguous += ctx - first;
        for t in 0..first {
            let r = s * ctx + t;
            report.compared += 1;
            report.mean_depth += (want.exits[t] + 1) as f64;
            if got.exits[r] != want.exits[t] {
                report.exit_mismatches += 1;
                continue;
            }
            let reference = nll(&want, w, t, vocab);
            let sensitivity = shifted.iter().map(|i| (nll(i, w, t, vocab) - reference).abs()).fold(0.0, f64::max);
            let error = (got.nll[r] - reference).abs();
            report.max_nll_error = report.max_nll_error.max(error);
            report.max_ratio = report.max_ratio.max(error / FLOOR.max(MARGIN * sensitivity));
            let (best, gap) = top(&want, t, vocab);
            if gap <= bound(gap, &shifted, |i| top(i, t, vocab).1) {
                report.ties += 1;
            } else if got.argmax[r] as usize != best {
                report.argmax_mismatches += 1;
            }
        }
    }
    report.mean_depth /= report.compared.max(1) as f64;
    report.passed = report.exit_mismatches == 0 && report.argmax_mismatches == 0 && report.max_ratio <= 1.0;
    Ok(report)
}
