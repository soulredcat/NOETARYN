// SPDX-License-Identifier: Apache-2.0
//! Engine qualification checks on a declared backbone shape (AGENTS.md M8):
//! the hand-derived gradient against central finite differences, tensor by
//! tensor, and the step invariance of isolated trace steps.

use serde::Serialize;

use crate::compute::cpu::parallel::par_map;
use crate::model::Steps;
use crate::support::rng::Rng;

use super::network::{gradient, loss};
use super::{infer, BackboneLayout, Objective};

/// Relative tolerance between the analytic and the numeric derivative.
pub const TOLERANCE: f64 = 1e-4;

/// Assumed relative roundoff of one f64 loss evaluation (64 ulps): the
/// absolute error floor of a finite difference is this times the loss
/// over the step.
const ROUNDOFF: f64 = 64.0 * f64::EPSILON;

/// One tensor's probes. A probe passes when `|a − n| ≤ TOLERANCE · (|a| +
/// |n|) + floor`, the roundoff floor of its finite difference; the ratio
/// of the two sides is `ratio` (pass ≤ 1). The plain relative error is
/// reported beside it, unforgiven.
#[derive(Debug, Clone, Serialize)]
pub struct TensorCheck {
    pub name: String,
    pub probes: usize,
    pub max_relative_error: f64,
    pub max_ratio: f64,
    /// Analytic derivative, numeric derivative and roundoff floor at the
    /// probe of the largest ratio.
    pub worst: [f64; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct GradientReport {
    pub tensors: Vec<TensorCheck>,
    pub max_relative_error: f64,
    pub max_ratio: f64,
    pub passed: bool,
}

/// Probes `probes` random coordinates of every tensor (all of a smaller
/// tensor) on `threads` CPU threads. Parameters are perturbed exactly in
/// f64; the numeric derivative is Richardson's extrapolation of central
/// differences at relative steps `step` and `step / 2`, which cancels the
/// `h²` error term and leaves `O(h⁴)`.
#[allow(clippy::too_many_arguments)]
pub fn gradient_check(layout: &BackboneLayout, params: &[f32], window: &[u32], weights: Objective, probes: usize, step: f64, seed: u64, threads: usize) -> GradientReport {
    let p64: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
    let (_, analytic) = gradient(layout, &p64, window, None, 1.0, weights);
    let mut rng = Rng::stream(seed, "backbone-gradient-check");
    let picks: Vec<(usize, usize)> = layout
        .tensors
        .iter()
        .enumerate()
        .flat_map(|(ti, t)| {
            let coords: Vec<usize> = if t.len() <= probes { (0..t.len()).collect() } else { (0..probes).map(|_| rng.index(t.len())).collect() };
            coords.into_iter().map(move |i| (ti, t.offset + i))
        })
        .collect();
    let errors = par_map(&picks, threads, || p64.clone(), |p, &(_, at)| {
        let original = p[at];
        let mut central = |h: f64| {
            p[at] = original + h;
            let up = loss(layout, p, window, None, 1.0, weights).value;
            p[at] = original - h;
            let down = loss(layout, p, window, None, 1.0, weights).value;
            p[at] = original;
            ((up - down) / (2.0 * h), ROUNDOFF * (up.abs() + down.abs()) / (2.0 * h))
        };
        let h = step * original.abs().max(1.0);
        let ((half, half_floor), (full, full_floor)) = (central(h / 2.0), central(h));
        let numeric = (4.0 * half - full) / 3.0;
        let floor = (4.0 * half_floor + full_floor) / 3.0;
        let (exact, gap) = (analytic[at], (analytic[at] - numeric).abs());
        let scale = exact.abs() + numeric.abs();
        (gap / scale.max(f64::MIN_POSITIVE), gap / (TOLERANCE * scale + floor), [exact, numeric, floor])
    });
    let mut tensors: Vec<TensorCheck> = layout.tensors.iter().map(|t| TensorCheck { name: t.name.clone(), probes: 0, max_relative_error: 0.0, max_ratio: 0.0, worst: [0.0; 3] }).collect();
    for (&(ti, _), (relative, ratio, values)) in picks.iter().zip(errors) {
        let t = &mut tensors[ti];
        t.probes += 1;
        t.max_relative_error = t.max_relative_error.max(relative);
        if ratio >= t.max_ratio {
            (t.max_ratio, t.worst) = (ratio, values);
        }
    }
    let max_relative_error = tensors.iter().map(|t| t.max_relative_error).fold(0.0, f64::max);
    let max_ratio = tensors.iter().map(|t| t.max_ratio).fold(0.0, f64::max);
    GradientReport { tensors, max_relative_error, max_ratio, passed: max_ratio <= 1.0 }
}

/// With isolated trace steps, a step's readout must not depend on how many
/// steps precede it: the last step of `?b=c,7` and of `?b=c,a,7` must give
/// bitwise identical logits. Needs byte tokens (vocabulary ≥ 257).
pub fn step_invariance(layout: &BackboneLayout, params: &[f32]) -> Result<bool, String> {
    let c = &layout.config;
    if c.steps != Steps::Isolated || c.vocab < 257 {
        return Err("step invariance needs isolated trace steps and byte tokens".into());
    }
    let doc = |text: &str| -> Vec<u32> { std::iter::once(256).chain(text.bytes().map(u32::from)).collect() };
    let (short, long) = (doc("q?b=c,7"), doc("q?b=c,a,7"));
    if long.len() > c.ctx {
        return Err(format!("step invariance needs a context of at least {} tokens", long.len()));
    }
    let last = |tokens: &[u32]| infer(layout, params, tokens, c.recursion.halt_threshold).logits[(tokens.len() - 1) * c.vocab..].to_vec();
    Ok(last(&short) == last(&long))
}
