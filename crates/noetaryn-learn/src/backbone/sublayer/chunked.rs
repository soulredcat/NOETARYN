// SPDX-License-Identifier: Apache-2.0
//! The chunkwise form of the recurrence (recurrence.rs), the reference of
//! the engine's chunkwise-parallel recurrence (BACKBONE.md, P2c).
//!
//! A chunk is a stretch of at most `chunk` tokens, each continuing from the
//! token before it; it starts from the state after its first token's
//! predecessor, or from zero. Within a chunk, with γ_t the decay
//! accumulated from the chunk's start through token t (per key channel),
//! the coordinates Ŝ = Diag(γ)⁻¹ S remove the decay, and the WY
//! representation of the delta rule (Yang et al., NeurIPS 2024; Gated
//! DeltaNet, ICLR 2025) gives every innovation δ = w ⊙ v − r of the chunk
//! from one triangular solve:
//! - `δ = (I + M)⁻¹ (U − E S₀)`, with `E_tc = b_tc k_tc γ_tc` and
//!   `M_ti = Σ_c b_tc k_tc k_ic γ_tc / γ_ic` for i < t;
//! - `o_t = S₀ᵀ (γ_t ⊙ q_t) + Σ_{i ≤ t} (Σ_c q_tc k_ic γ_tc / γ_ic) δ_i`;
//! - `S_t = Diag(γ_t) S₀ + Σ_{i ≤ t} (k_i ⊙ γ_t / γ_i) δ_iᵀ`.
//!
//! Every ratio γ_t / γ_i with i ≤ t is a product of decays, at most 1, and
//! is computed from a difference of log-decays, so none overflows however
//! long the chunk; this is the role of GLA's secondary chunking (Yang et
//! al., ICML 2024) in FP32 kernels.

use super::recurrence::Inputs;

/// The chunks of `pred`: (first token, number of tokens).
fn chunks(pred: &[Option<usize>], chunk: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (t, &before) in pred.iter().enumerate() {
        match out.last_mut() {
            Some((first, n)) if before == t.checked_sub(1) && before.is_some() && *n < chunk && *first + *n == t => *n += 1,
            _ => out.push((t, 1)),
        }
    }
    out
}

/// Runs the recurrence chunk by chunk; returns the outputs and every state
/// in the layouts of `recur`.
pub(super) fn recur_chunked(x: &Inputs<'_>, pred: &[Option<usize>], (heads, kd, vd): (usize, usize, usize), chunk: usize) -> (Vec<f64>, Vec<f64>) {
    let rows = pred.len();
    let span = kd * vd;
    let mut states = vec![0.0; rows * heads * span];
    let mut out = vec![0.0; rows * heads * vd];
    for (first, n) in chunks(pred, chunk.max(1)) {
        for h in 0..heads {
            let at = |t: usize, width: usize| (t * heads + h) * width;
            let s0: Vec<f64> = pred[first].map_or(vec![0.0; span], |p| states[at(p, span)..at(p, span) + span].to_vec());
            // Log-decay accumulated through each token of the chunk.
            let mut lg = vec![0.0; n * kd];
            for a in 0..n {
                for c in 0..kd {
                    lg[a * kd + c] = x.alpha[at(first + a, kd) + c].ln() + if a > 0 { lg[(a - 1) * kd + c] } else { 0.0 };
                }
            }
            let ratio = |a: usize, i: usize, c: usize| (lg[a * kd + c] - lg[i * kd + c]).exp();
            let (k, q, b) = (|t: usize, c: usize| x.k[at(t, kd) + c], |t: usize, c: usize| x.q[at(t, kd) + c], |t: usize, c: usize| x.erase[at(t, kd) + c]);
            // δ by forward substitution through (I + M).
            let mut delta = vec![0.0; n * vd];
            for a in 0..n {
                let t = first + a;
                for j in 0..vd {
                    let u = x.write[at(t, vd) + j] * x.v[at(t, vd) + j];
                    let e_s0: f64 = (0..kd).map(|c| b(t, c) * k(t, c) * lg[a * kd + c].exp() * s0[c * vd + j]).sum();
                    let m_delta: f64 = (0..a).map(|i| (0..kd).map(|c| b(t, c) * k(t, c) * k(first + i, c) * ratio(a, i, c)).sum::<f64>() * delta[i * vd + j]).sum();
                    delta[a * vd + j] = u - e_s0 - m_delta;
                }
            }
            for a in 0..n {
                let t = first + a;
                for j in 0..vd {
                    let from_start: f64 = (0..kd).map(|c| q(t, c) * lg[a * kd + c].exp() * s0[c * vd + j]).sum();
                    let within: f64 = (0..=a).map(|i| (0..kd).map(|c| q(t, c) * k(first + i, c) * ratio(a, i, c)).sum::<f64>() * delta[i * vd + j]).sum();
                    out[at(t, vd) + j] = from_start + within;
                    for c in 0..kd {
                        let carried: f64 = (0..=a).map(|i| k(first + i, c) * ratio(a, i, c) * delta[i * vd + j]).sum();
                        states[at(t, span) + c * vd + j] = lg[a * kd + c].exp() * s0[c * vd + j] + carried;
                    }
                }
            }
        }
    }
    (out, states)
}
