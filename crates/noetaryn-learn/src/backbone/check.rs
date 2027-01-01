// SPDX-License-Identifier: Apache-2.0
//! Engine qualification checks on a declared backbone shape (AGENTS.md M8):
//! the hand-derived gradient against central finite differences, tensor by
//! tensor, the step invariance of isolated trace steps, and the reference's
//! own conditioning, which bounds every engine's errors (old-issue-17).

use serde::Serialize;

use crate::compute::cpu::parallel::par_map;
use crate::model::Steps;
use crate::support::rng::Rng;
use crate::support::worst::{exceeds, max_error, worse};

use super::network::{gradient, loss, readout_squares};
use super::ops::EPS;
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
        t.max_relative_error = worse(t.max_relative_error, relative);
        if ratio == t.max_ratio || exceeds(ratio, t.max_ratio) {
            (t.max_ratio, t.worst) = (ratio, values);
        }
    }
    let max_relative_error = max_error(tensors.iter().map(|t| t.max_relative_error));
    let max_ratio = max_error(tensors.iter().map(|t| t.max_ratio));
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

/// The census bounds of readout mean squares, as multiples of ε.
const CENSUS: [f64; 4] = [1.0, 10.0, 100.0, 1000.0];

/// The Gated DeltaNet-2 readouts of a pass, before their output
/// normalization. Below ε the normalization scales a readout by nearly
/// 1/√ε, and its curvature, which the gradient passes through, grows as
/// 1/(mean square + ε).
#[derive(Debug, Clone, Serialize)]
pub struct ReadoutCensus {
    pub readouts: usize,
    pub epsilon: f64,
    /// Readouts whose mean square lies below ε times 1, 10, 100 and 1000.
    pub below: [usize; 4],
    pub min_rms: f64,
    pub median_rms: f64,
}

/// The reference's own conditioning: how far its objective and each
/// tensor's gradient, summed over the windows, move when every parameter
/// of the tensors whose names contain `group` (all tensors without one)
/// is scaled by 1 + `roundoff` times a standard normal. Each measure is the
/// largest over the seeded perturbations, relative to the objective and to
/// the tensor's largest gradient entry. `sampling` is the same measure
/// between the gradient of the windows and that of as many other windows:
/// the noise of a minibatch of that size, which training already carries.
/// `noise_ratio` is the largest ratio of the two, over the tensors whose
/// gradient the windows move.
#[derive(Debug, Clone, Serialize)]
pub struct Conditioning {
    pub roundoff: f64,
    pub group: Option<String>,
    pub perturbed_parameters: usize,
    pub perturbations: usize,
    pub objective: f64,
    pub tensors: Vec<(String, f64)>,
    pub max_gradient: f64,
    pub worst: String,
    pub sampling: Vec<(String, f64)>,
    pub noise_ratio: f64,
    pub noise_worst: String,
    pub readouts: ReadoutCensus,
}

/// Measures [`Conditioning`] on `windows` of `ctx + 1` tokens against as
/// many `others` with `perturbations` draws, on `threads` CPU threads.
#[allow(clippy::too_many_arguments)]
pub fn conditioning(layout: &BackboneLayout, params: &[f32], (windows, others): (&[Vec<u32>], &[Vec<u32>]), weights: Objective, roundoff: f64, group: Option<&str>, perturbations: usize, seed: u64, threads: usize) -> Conditioning {
    assert_eq!(windows.len(), others.len(), "the sampling noise compares sums of as many windows");
    let p64: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
    let chosen: Vec<_> = layout.tensors.iter().filter(|t| group.is_none_or(|g| t.name.contains(g))).collect();
    let mut rng = Rng::stream(seed, "backbone-conditioning");
    let mut draws = vec![p64.clone()];
    for _ in 0..perturbations {
        let mut p = p64.clone();
        for t in &chosen {
            for v in &mut p[t.offset..t.offset + t.len()] {
                *v *= 1.0 + roundoff * rng.normal();
            }
        }
        draws.push(p);
    }
    // The other windows are a last set, at the unperturbed parameters.
    let all: Vec<&Vec<u32>> = windows.iter().chain(others).collect();
    let jobs: Vec<(usize, usize)> = (0..draws.len()).flat_map(|d| (0..windows.len()).map(move |w| (d, w))).chain((0..others.len()).map(|w| (draws.len(), windows.len() + w))).collect();
    let at = |d: usize| if d < draws.len() { &draws[d] } else { &draws[0] };
    let results = par_map(&jobs, threads, || (), |_, &(d, w)| gradient(layout, at(d), all[w], None, 1.0, weights));
    let mut sums = vec![(0.0, vec![0.0; layout.total]); draws.len() + 1];
    for (&(d, _), (loss, g)) in jobs.iter().zip(results) {
        sums[d].0 += loss.value;
        for (a, b) in sums[d].1.iter_mut().zip(&g) {
            *a += b;
        }
    }
    let (value, reference) = (sums[0].0, &sums[0].1);
    let (shifted, other) = (&sums[1..=perturbations], &sums[perturbations + 1].1);
    let objective = max_error(shifted.iter().map(|s| (s.0 - value).abs() / value.abs().max(f64::MIN_POSITIVE)));
    // Each tensor's largest gap from the reference gradient, over its
    // largest entry.
    let gap = |b: &[f64], span: std::ops::Range<usize>| max_error(reference[span.clone()].iter().zip(&b[span]).map(|(x, y)| (x - y).abs()));
    let per_tensor = |moved: &dyn Fn(std::ops::Range<usize>) -> f64| -> Vec<(String, f64)> {
        let relative = |span: std::ops::Range<usize>| moved(span.clone()) / reference[span].iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
        layout.tensors.iter().map(|t| (t.name.clone(), relative(t.offset..t.offset + t.len()))).collect()
    };
    let tensors = per_tensor(&|span| max_error(shifted.iter().map(|s| gap(&s.1, span.clone()))));
    let sampling = per_tensor(&|span| gap(other, span));
    let ratios = tensors.iter().zip(&sampling).filter(|(_, s)| s.1 > 0.0).map(|(t, s)| (t.0.clone(), t.1 / s.1));
    let (noise_worst, noise_ratio) = ratios.fold((String::new(), 0.0), |(n, m), (name, r)| if exceeds(r, m) { (name, r) } else { (n, m) });
    let (worst, max_gradient) = tensors.iter().fold((String::new(), 0.0), |(n, m), (name, v)| if exceeds(*v, m) { (name.clone(), *v) } else { (n, m) });
    let mut squares: Vec<f64> = par_map(windows, threads, || (), |_, w| readout_squares(layout, &p64, &w[..w.len() - 1])).concat();
    squares.sort_by(f64::total_cmp);
    let below = CENSUS.map(|k| squares.partition_point(|&m| m < k * EPS));
    let rms = |i: usize| squares.get(i).map_or(0.0, |m| m.sqrt());
    let readouts = ReadoutCensus { readouts: squares.len(), epsilon: EPS, below, min_rms: rms(0), median_rms: rms(squares.len() / 2) };
    let perturbed_parameters = chosen.iter().map(|t| t.len()).sum();
    Conditioning { roundoff, group: group.map(str::to_owned), perturbed_parameters, perturbations, objective, tensors, max_gradient, worst, sampling, noise_ratio, noise_worst, readouts }
}
