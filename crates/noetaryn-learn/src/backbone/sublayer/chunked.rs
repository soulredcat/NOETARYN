// SPDX-License-Identifier: Apache-2.0
//! The chunkwise form of the recurrence (recurrence.rs), the reference of
//! the engine's chunkwise-parallel recurrence (BACKBONE.md, P2c).
//!
//! A chunk is a stretch of at most `chunk` tokens, each continuing from the
//! token before it; it starts from the state after its first token's
//! predecessor, or from zero. A chunk also ends at every token a later
//! token branches from, so a state that several chains continue from is
//! always the end of a chunk. Within a chunk, with γ_t the decay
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
//!
//! The adjoint runs the chunks in reverse. Given the gradients of a chunk's
//! outputs and of its end state, `dδ = Aᵀ dO + K̃ dS_end` with `A_ti` and
//! `K̃_ic = k_ic γ_nc / γ_ic` the coefficients above, one solve of the
//! transposed triangle gives `dR = (I + M)⁻ᵀ dδ` (so `dU = dR`), and every
//! coefficient's gradient follows from the outer products `dO δᵀ`,
//! `−dR δᵀ`, `dO S₀ᵀ`, `−dR S₀ᵀ` and `δ dS_endᵀ`; the log-decay gradients
//! accumulate in reverse to the decays.

use super::recurrence::{InputGrads, Inputs};

/// The chunks of `pred`: (first token, number of tokens).
fn chunks(pred: &[Option<usize>], chunk: usize) -> Vec<(usize, usize)> {
    let mut target = vec![false; pred.len()];
    for (t, &before) in pred.iter().enumerate() {
        if let Some(p) = before.filter(|&p| p + 1 != t) {
            target[p] = true;
        }
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (t, &before) in pred.iter().enumerate() {
        match out.last_mut() {
            Some((first, n)) if before.is_some() && before == t.checked_sub(1) && *n < chunk && !target[t - 1] && *first + *n == t => *n += 1,
            _ => out.push((t, 1)),
        }
    }
    out
}

/// Log-decays accumulated through each token of a chunk, and its
/// innovations by forward substitution through (I + M).
fn local(x: &Inputs<'_>, at: &dyn Fn(usize, usize) -> usize, (first, n): (usize, usize), s0: &[f64], (kd, vd): (usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let mut lg = vec![0.0; n * kd];
    for a in 0..n {
        for c in 0..kd {
            lg[a * kd + c] = x.alpha[at(first + a, kd) + c].ln() + if a > 0 { lg[(a - 1) * kd + c] } else { 0.0 };
        }
    }
    let (k, b) = (|t: usize, c: usize| x.k[at(t, kd) + c], |t: usize, c: usize| x.erase[at(t, kd) + c]);
    let mut delta = vec![0.0; n * vd];
    for a in 0..n {
        let t = first + a;
        for j in 0..vd {
            let u = x.write[at(t, vd) + j] * x.v[at(t, vd) + j];
            let e_s0: f64 = (0..kd).map(|c| b(t, c) * k(t, c) * lg[a * kd + c].exp() * s0[c * vd + j]).sum();
            let m_delta: f64 = (0..a).map(|i| (0..kd).map(|c| b(t, c) * k(t, c) * k(first + i, c) * (lg[a * kd + c] - lg[i * kd + c]).exp()).sum::<f64>() * delta[i * vd + j]).sum();
            delta[a * vd + j] = u - e_s0 - m_delta;
        }
    }
    (lg, delta)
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
            let (lg, delta) = local(x, &at, (first, n), &s0, (kd, vd));
            let ratio = |a: usize, i: usize, c: usize| (lg[a * kd + c] - lg[i * kd + c]).exp();
            let (k, q) = (|t: usize, c: usize| x.k[at(t, kd) + c], |t: usize, c: usize| x.q[at(t, kd) + c]);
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

/// Adjoint of [`recur_chunked`] for output gradients `dout`, chunk by chunk
/// in reverse; it equals `recur_backward`.
pub(super) fn recur_chunked_backward(dout: &[f64], x: &Inputs<'_>, pred: &[Option<usize>], (heads, kd, vd): (usize, usize, usize), chunk: usize) -> InputGrads {
    let (_, states) = recur_chunked(x, pred, (heads, kd, vd), chunk);
    let span = kd * vd;
    let zeros = |n: usize| vec![0.0; n];
    let mut g = InputGrads { q: zeros(x.q.len()), k: zeros(x.k.len()), v: zeros(x.v.len()), erase: zeros(x.k.len()), write: zeros(x.v.len()), alpha: zeros(x.k.len()) };
    let mut dstate = zeros(states.len());
    for (first, n) in chunks(pred, chunk.max(1)).into_iter().rev() {
        for h in 0..heads {
            let at = |t: usize, width: usize| (t * heads + h) * width;
            let s0: Vec<f64> = pred[first].map_or(zeros(span), |p| states[at(p, span)..at(p, span) + span].to_vec());
            let (lg, delta) = local(x, &at, (first, n), &s0, (kd, vd));
            let last = n - 1;
            let ds_end = dstate[at(first + last, span)..at(first + last, span) + span].to_vec();
            let (q, k, b) = (|t: usize, c: usize| x.q[at(t, kd) + c], |t: usize, c: usize| x.k[at(t, kd) + c], |t: usize, c: usize| x.erase[at(t, kd) + c]);
            let ratio = |a: usize, i: usize, c: usize| (lg[a * kd + c] - lg[i * kd + c]).exp();
            let d_o = |a: usize, j: usize| dout[at(first + a, vd) + j];
            // dδ = Aᵀ dO + K̃ dS_end, then dR = (I + M)⁻ᵀ dδ.
            let mut dr = zeros(n * vd);
            for a in (0..n).rev() {
                for j in 0..vd {
                    let from_out: f64 = (a..n).map(|t| (0..kd).map(|c| q(first + t, c) * k(first + a, c) * ratio(t, a, c)).sum::<f64>() * d_o(t, j)).sum();
                    let from_end: f64 = (0..kd).map(|c| k(first + a, c) * ratio(last, a, c) * ds_end[c * vd + j]).sum();
                    let later: f64 = (a + 1..n).map(|t| (0..kd).map(|c| b(first + t, c) * k(first + t, c) * k(first + a, c) * ratio(t, a, c)).sum::<f64>() * dr[t * vd + j]).sum();
                    dr[a * vd + j] = from_out + from_end - later;
                }
            }
            let mut dlg = zeros(n * kd);
            let mut ds0 = zeros(span);
            for a in 0..n {
                let t = first + a;
                for j in 0..vd {
                    g.write[at(t, vd) + j] += dr[a * vd + j] * x.v[at(t, vd) + j];
                    g.v[at(t, vd) + j] += dr[a * vd + j] * x.write[at(t, vd) + j];
                }
                for c in 0..kd {
                    let gamma = lg[a * kd + c].exp();
                    let (mut dq_tilde, mut de) = (0.0, 0.0);
                    for j in 0..vd {
                        dq_tilde += d_o(a, j) * s0[c * vd + j];
                        de -= dr[a * vd + j] * s0[c * vd + j];
                        ds0[c * vd + j] += q(t, c) * gamma * d_o(a, j) - b(t, c) * k(t, c) * gamma * dr[a * vd + j];
                    }
                    g.q[at(t, kd) + c] += dq_tilde * gamma;
                    g.erase[at(t, kd) + c] += de * k(t, c) * gamma;
                    g.k[at(t, kd) + c] += de * b(t, c) * gamma;
                    dlg[a * kd + c] += (dq_tilde * q(t, c) + de * b(t, c) * k(t, c)) * gamma;
                    // The end state carries k_a γ_n / γ_a δ_a.
                    let dk_tilde: f64 = (0..vd).map(|j| delta[a * vd + j] * ds_end[c * vd + j]).sum();
                    let carried = k(t, c) * ratio(last, a, c);
                    g.k[at(t, kd) + c] += dk_tilde * ratio(last, a, c);
                    dlg[last * kd + c] += dk_tilde * carried;
                    dlg[a * kd + c] -= dk_tilde * carried;
                }
                // Coefficients of later tokens on this one: M (i < t) and A (i ≤ t).
                for i in 0..=a {
                    let dm: f64 = if i < a { -(0..vd).map(|j| dr[a * vd + j] * delta[i * vd + j]).sum::<f64>() } else { 0.0 };
                    let da: f64 = (0..vd).map(|j| d_o(a, j) * delta[i * vd + j]).sum();
                    for c in 0..kd {
                        let r = ratio(a, i, c);
                        let (m_term, a_term) = (b(t, c) * k(t, c) * k(first + i, c) * r, q(t, c) * k(first + i, c) * r);
                        g.erase[at(t, kd) + c] += dm * k(t, c) * k(first + i, c) * r;
                        g.k[at(t, kd) + c] += dm * b(t, c) * k(first + i, c) * r;
                        g.k[at(first + i, kd) + c] += dm * b(t, c) * k(t, c) * r + da * q(t, c) * r;
                        g.q[at(t, kd) + c] += da * k(first + i, c) * r;
                        dlg[a * kd + c] += dm * m_term + da * a_term;
                        dlg[i * kd + c] -= dm * m_term + da * a_term;
                    }
                }
            }
            for c in 0..kd {
                let gamma = lg[last * kd + c].exp();
                for j in 0..vd {
                    dlg[last * kd + c] += gamma * ds_end[c * vd + j] * s0[c * vd + j];
                    ds0[c * vd + j] += gamma * ds_end[c * vd + j];
                }
            }
            // ℓ_a sums the log-decays through token a.
            let mut tail = vec![0.0; kd];
            for a in (0..n).rev() {
                for c in 0..kd {
                    tail[c] += dlg[a * kd + c];
                    g.alpha[at(first + a, kd) + c] += tail[c] / x.alpha[at(first + a, kd) + c];
                }
            }
            if let Some(p) = pred[first] {
                for (d, s) in dstate[at(p, span)..at(p, span) + span].iter_mut().zip(&ds0) {
                    *d += s;
                }
            }
        }
    }
    g
}
