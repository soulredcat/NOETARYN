// SPDX-License-Identifier: Apache-2.0
//! The arithmetic of the mixture rules: shares under caps (water-filling)
//! and the learning-progress update.

use super::MixtureState;

/// The shares closest to `want` in proportion whose every entry stays
/// within its cap: `min(cap, λ·want)` summing to one. Shares the capped
/// branches cannot take go to the others; when even the caps together
/// fall short of one, the shares are the caps rescaled.
pub(super) fn capped(want: &[f64], caps: &[f64]) -> Vec<f64> {
    let room: f64 = caps.iter().sum();
    if room <= 1.0 {
        return caps.iter().map(|c| if room > 0.0 { c / room } else { 0.0 }).collect();
    }
    let mut fixed = vec![false; want.len()];
    loop {
        let left = 1.0 - (0..want.len()).filter(|&i| fixed[i]).map(|i| caps[i]).sum::<f64>();
        let free: f64 = (0..want.len()).filter(|&i| !fixed[i]).map(|i| want[i]).sum();
        if free <= 0.0 {
            // Nothing the rule wants is left uncapped: the rest goes to the
            // branches with room, in proportion to it.
            let spare: f64 = (0..want.len()).filter(|&i| !fixed[i]).map(|i| caps[i]).sum();
            return (0..want.len()).map(|i| if fixed[i] { caps[i] } else { caps[i] * left / spare }).collect();
        }
        let scale = left / free;
        let over: Vec<usize> = (0..want.len()).filter(|&i| !fixed[i] && want[i] * scale > caps[i]).collect();
        if over.is_empty() {
            return (0..want.len()).map(|i| if fixed[i] { caps[i] } else { want[i] * scale }).collect();
        }
        over.into_iter().for_each(|i| fixed[i] = true);
    }
}

/// The shares the progress rule wants after an evaluation that measured
/// `measured`: the current shares exponentiated by smoothed learning
/// progress, then mixed with equal shares by `floor`.
pub(super) fn progress(s: &mut MixtureState, measured: &[Option<f64>], rate: f64, smoothing: f64, floor: f64) -> Vec<f64> {
    let m = s.weights.len();
    let total = s.round.iter().sum::<u64>();
    let equal = s.base(&super::MixtureRule::Stratified);
    for (i, now) in measured.iter().enumerate() {
        let gain = match (s.last[i], *now) {
            (Some(before), Some(now)) if total > 0 => {
                let share = s.round[i] as f64 / total as f64;
                (now - before).abs() / share.max(floor / m as f64)
            }
            _ => 0.0,
        };
        s.progress[i] = smoothing * s.progress[i] + (1.0 - smoothing) * gain;
    }
    let top = s.progress.iter().copied().fold(0.0, f64::max);
    let mut want: Vec<f64> = (0..m).map(|i| if top > 0.0 { s.weights[i] * (rate * s.progress[i] / top).exp() } else { s.weights[i] }).collect();
    let sum: f64 = want.iter().sum();
    want.iter_mut().zip(&equal).for_each(|(w, e)| *w = (1.0 - floor) * *w / sum.max(f64::MIN_POSITIVE) + floor * e);
    want
}
