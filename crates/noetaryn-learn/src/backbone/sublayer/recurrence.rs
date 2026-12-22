// SPDX-License-Identifier: Apache-2.0
//! The Gated DeltaNet-2 state recurrence (Hatamizadeh et al., arXiv
//! 2605.22791) in its sequential form, with its exact reverse-time adjoint,
//! and the depthwise causal convolution. Both follow each token's visible
//! chain: with isolated trace steps, the first token of a later step
//! continues from the token before the trace, so every step is the same
//! function of the prompt and its own tokens (model/steps.rs).
//!
//! Per head, with state `S ∈ R^{K×V}`:
//! `S̄ = Diag(α) S_prev`, `r = S̄ᵀ(b ⊙ k)`, `S = S̄ + k (w ⊙ v − r)ᵀ`,
//! `o = Sᵀ q`.

use crate::model::Slot;

/// Each token's predecessor on its visible chain.
pub(super) fn predecessors(slots: &[Slot]) -> Vec<Option<usize>> {
    slots
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let (a, b) = (s.hole[0] as usize, s.hole[1] as usize);
            if a < b && i == b {
                a.checked_sub(1)
            } else {
                i.checked_sub(1)
            }
        })
        .collect()
}

/// `y[i,c] = Σ_τ w[c,τ] x[a_τ(i), c]`, where `a_τ(i)` is the τ-th ancestor
/// of token `i` on its chain (`a_0(i) = i`).
pub(super) fn conv(x: &[f64], w: &[f64], pred: &[Option<usize>], taps: usize) -> Vec<f64> {
    let channels = w.len() / taps;
    let mut y = vec![0.0; x.len()];
    for i in 0..x.len() / channels {
        let mut at = Some(i);
        for tau in 0..taps {
            let Some(j) = at else { break };
            for c in 0..channels {
                y[i * channels + c] += w[c * taps + tau] * x[j * channels + c];
            }
            at = pred[j];
        }
    }
    y
}

/// Adjoint of [`conv`].
pub(super) fn conv_backward(dy: &[f64], x: &[f64], w: &[f64], pred: &[Option<usize>], taps: usize, dx: &mut [f64], dw: &mut [f64]) {
    let channels = w.len() / taps;
    for i in 0..x.len() / channels {
        let mut at = Some(i);
        for tau in 0..taps {
            let Some(j) = at else { break };
            for c in 0..channels {
                dx[j * channels + c] += w[c * taps + tau] * dy[i * channels + c];
                dw[c * taps + tau] += dy[i * channels + c] * x[j * channels + c];
            }
            at = pred[j];
        }
    }
}

/// Per-token inputs of the recurrence: `q`, `k`, the erase gate `b` and the
/// decay `α` (`rows × heads·K`); `v` and the write gate `w` (`rows × heads·V`).
pub(super) struct Inputs<'a> {
    pub q: &'a [f64],
    pub k: &'a [f64],
    pub v: &'a [f64],
    pub erase: &'a [f64],
    pub write: &'a [f64],
    pub alpha: &'a [f64],
}

/// Gradients of the [`Inputs`], in the same layout.
pub(super) struct InputGrads {
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub erase: Vec<f64>,
    pub write: Vec<f64>,
    pub alpha: Vec<f64>,
}

/// Runs the recurrence; returns the outputs (`rows × heads·V`) and every
/// state (`rows × heads × K × V`).
pub(super) fn recur(x: &Inputs<'_>, pred: &[Option<usize>], heads: usize, kd: usize, vd: usize) -> (Vec<f64>, Vec<f64>) {
    let rows = pred.len();
    let span = kd * vd;
    let mut states = vec![0.0; rows * heads * span];
    let mut out = vec![0.0; rows * heads * vd];
    let mut r = vec![0.0; vd];
    for (i, &before) in pred.iter().enumerate() {
        for h in 0..heads {
            let (ko, vo) = ((i * heads + h) * kd, (i * heads + h) * vd);
            let base = (i * heads + h) * span;
            if let Some(p) = before {
                let prev = (p * heads + h) * span;
                for c in 0..kd {
                    for j in 0..vd {
                        states[base + c * vd + j] = x.alpha[ko + c] * states[prev + c * vd + j];
                    }
                }
            }
            r.fill(0.0);
            for c in 0..kd {
                let e = x.erase[ko + c] * x.k[ko + c];
                for (j, rj) in r.iter_mut().enumerate() {
                    *rj += states[base + c * vd + j] * e;
                }
            }
            for c in 0..kd {
                for j in 0..vd {
                    let s = &mut states[base + c * vd + j];
                    *s += x.k[ko + c] * (x.write[vo + j] * x.v[vo + j] - r[j]);
                    out[vo + j] += *s * x.q[ko + c];
                }
            }
        }
    }
    (out, states)
}

/// Adjoint of [`recur`] for output gradients `dout`.
pub(super) fn recur_backward(dout: &[f64], x: &Inputs<'_>, states: &[f64], pred: &[Option<usize>], (heads, kd, vd): (usize, usize, usize)) -> InputGrads {
    let rows = pred.len();
    let span = kd * vd;
    let zeros = |n: usize| vec![0.0; n];
    let mut g = InputGrads { q: zeros(x.q.len()), k: zeros(x.k.len()), v: zeros(x.v.len()), erase: zeros(x.k.len()), write: zeros(x.v.len()), alpha: zeros(x.k.len()) };
    let mut acc = zeros(states.len());
    let (mut sbar, mut ds, mut r, mut dzr) = (zeros(span), zeros(span), zeros(vd), zeros(vd));
    for i in (0..rows).rev() {
        for h in 0..heads {
            let (ko, vo, base) = ((i * heads + h) * kd, (i * heads + h) * vd, (i * heads + h) * span);
            let prev = pred[i].map(|p| (p * heads + h) * span);
            for c in 0..kd {
                for j in 0..vd {
                    let idx = c * vd + j;
                    ds[idx] = acc[base + idx] + x.q[ko + c] * dout[vo + j];
                    g.q[ko + c] += states[base + idx] * dout[vo + j];
                    sbar[idx] = prev.map_or(0.0, |p| x.alpha[ko + c] * states[p + idx]);
                }
            }
            r.fill(0.0);
            for c in 0..kd {
                let e = x.erase[ko + c] * x.k[ko + c];
                for (j, rj) in r.iter_mut().enumerate() {
                    *rj += sbar[c * vd + j] * e;
                }
            }
            dzr.fill(0.0);
            for c in 0..kd {
                for j in 0..vd {
                    let d = ds[c * vd + j];
                    g.k[ko + c] += d * (x.write[vo + j] * x.v[vo + j] - r[j]);
                    dzr[j] += d * x.k[ko + c];
                }
            }
            for c in 0..kd {
                let e = x.erase[ko + c] * x.k[ko + c];
                let mut de = 0.0;
                let mut dalpha = 0.0;
                for (j, &dz) in dzr.iter().enumerate() {
                    let idx = c * vd + j;
                    de -= sbar[idx] * dz;
                    let dsbar = ds[idx] - e * dz;
                    if let Some(p) = prev {
                        dalpha += dsbar * states[p + idx];
                        acc[p + idx] += x.alpha[ko + c] * dsbar;
                    }
                }
                g.alpha[ko + c] += dalpha;
                g.erase[ko + c] += de * x.k[ko + c];
                g.k[ko + c] += de * x.erase[ko + c];
            }
            for (j, dz) in dzr.iter().enumerate() {
                g.write[vo + j] += dz * x.v[vo + j];
                g.v[vo + j] += dz * x.write[vo + j];
            }
        }
    }
    g
}
