// SPDX-License-Identifier: Apache-2.0
//! The Gated DeltaNet-2 mixer around its recurrence (recurrence.rs):
//! - q and k: projection, causal convolution, SiLU, L2 normalization per head;
//! - v: projection, causal convolution, SiLU;
//! - erase gate `b = σ(x W_erase)` per key channel, write gate
//!   `w = σ(x W_write)` per value channel;
//! - decay `α = exp(−exp(a) · softplus(x W_decay + bias))` per key channel,
//!   with one rate `a` per head;
//! - output: per-head RMSNorm, a SiLU gate from `x W_gate`, projection.

use crate::backbone::DeltaShape;
use crate::model::Slot;

use super::super::ops::{matmul, matmul_backward, normalize, normalize_backward, sigmoid, silu, silu_grad, softplus, Normed};
use super::recurrence::{conv, conv_backward, predecessors, recur, recur_backward, Inputs};

/// Pre-activations of the seven input projections, in offset order.
const PROJECTIONS: usize = 7;

pub(in crate::backbone) struct DeltaCache {
    pre: [Vec<f64>; PROJECTIONS],
    pred: Vec<Option<usize>>,
    conv: [Vec<f64>; 3],
    qa: Vec<f64>,
    qn: Normed,
    ka: Vec<f64>,
    kn: Normed,
    v: Vec<f64>,
    erase: Vec<f64>,
    write: Vec<f64>,
    u: Vec<f64>,
    decay: Vec<f64>,
    alpha: Vec<f64>,
    states: Vec<f64>,
    o: Vec<f64>,
    on: Normed,
    gated: Vec<f64>,
}

impl DeltaCache {
    /// The mean square of each head's readout at each row, before the
    /// output normalization.
    pub(in crate::backbone) fn readout_squares(&self, value_dim: usize) -> impl Iterator<Item = f64> + '_ {
        self.o.chunks_exact(value_dim).map(move |r| r.iter().map(|v| v * v).sum::<f64>() / value_dim as f64)
    }
}

fn widths(g: DeltaShape) -> [usize; PROJECTIONS] {
    let (k, v) = (g.heads * g.key_dim, g.heads * g.value_dim);
    [k, k, v, k, v, k, v]
}

/// Forward of one sequence `x` (`rows × d`). `off`: `w_q`, `w_k`, `w_v`,
/// `w_erase`, `w_write`, `w_decay`, `w_gate`, `w_o`, `conv_q`, `conv_k`,
/// `conv_v`, `a_log`, `decay_bias`, `out_norm.g`.
pub(in crate::backbone) fn delta(p: &[f64], off: &[usize], x: &[f64], slots: &[Slot], g: DeltaShape, d: usize) -> (Vec<f64>, DeltaCache) {
    let rows = x.len() / d;
    let (hk, hv) = (g.heads * g.key_dim, g.heads * g.value_dim);
    let w = widths(g);
    let pre: [Vec<f64>; PROJECTIONS] = std::array::from_fn(|i| matmul(x, &p[off[i]..][..d * w[i]], rows, d, w[i]));
    let pred = predecessors(slots);
    let conv: [Vec<f64>; 3] = std::array::from_fn(|i| conv(&pre[i], &p[off[8 + i]..][..w[i] * g.conv], &pred, g.conv));
    let qa: Vec<f64> = conv[0].iter().map(|&z| silu(z)).collect();
    let ka: Vec<f64> = conv[1].iter().map(|&z| silu(z)).collect();
    let v: Vec<f64> = conv[2].iter().map(|&z| silu(z)).collect();
    let (qn, kn) = (normalize(&qa, None, g.key_dim, false), normalize(&ka, None, g.key_dim, false));
    let erase: Vec<f64> = pre[3].iter().map(|&z| sigmoid(z)).collect();
    let write: Vec<f64> = pre[4].iter().map(|&z| sigmoid(z)).collect();
    let u: Vec<f64> = pre[5].iter().enumerate().map(|(i, z)| z + p[off[12] + i % hk]).collect();
    let decay: Vec<f64> = u.iter().enumerate().map(|(i, &z)| -p[off[11] + (i % hk) / g.key_dim].exp() * softplus(z)).collect();
    let alpha: Vec<f64> = decay.iter().map(|z| z.exp()).collect();
    let inputs = Inputs { q: &qn.y, k: &kn.y, v: &v, erase: &erase, write: &write, alpha: &alpha };
    let (o, states) = recur(&inputs, &pred, g.heads, g.key_dim, g.value_dim);
    let on = normalize(&o, Some(&p[off[13]..][..g.value_dim]), g.value_dim, true);
    let gated: Vec<f64> = on.y.iter().zip(&pre[6]).map(|(a, &z)| a * silu(z)).collect();
    let out = matmul(&gated, &p[off[7]..][..hv * d], rows, hv, d);
    (out, DeltaCache { pre, pred, conv, qa, qn, ka, kn, v, erase, write, u, decay, alpha, states, o, on, gated })
}

/// Adjoint of [`delta`]: adds parameter gradients into `grad`, returns `dx`.
#[allow(clippy::too_many_arguments)]
pub(in crate::backbone) fn delta_backward(dout: &[f64], p: &[f64], off: &[usize], x: &[f64], g: DeltaShape, d: usize, c: &DeltaCache, grad: &mut [f64]) -> Vec<f64> {
    let rows = x.len() / d;
    let (hk, hv) = (g.heads * g.key_dim, g.heads * g.value_dim);
    let w = widths(g);
    let mut dgated = vec![0.0; rows * hv];
    matmul_backward(dout, &c.gated, &p[off[7]..][..hv * d], (rows, hv, d), &mut dgated, &mut grad[off[7]..][..hv * d]);
    let mut dpre: [Vec<f64>; PROJECTIONS] = std::array::from_fn(|i| vec![0.0; rows * w[i]]);
    let don: Vec<f64> = dgated.iter().zip(&c.pre[6]).map(|(a, &z)| a * silu(z)).collect();
    for i in 0..rows * hv {
        dpre[6][i] = dgated[i] * c.on.y[i] * silu_grad(c.pre[6][i]);
    }
    let mut d_o = vec![0.0; rows * hv];
    normalize_backward(&don, &c.o, &c.on, Some(&p[off[13]..][..g.value_dim]), g.value_dim, true, &mut d_o, Some(&mut grad[off[13]..][..g.value_dim]));
    let inputs = Inputs { q: &c.qn.y, k: &c.kn.y, v: &c.v, erase: &c.erase, write: &c.write, alpha: &c.alpha };
    let r = recur_backward(&d_o, &inputs, &c.states, &c.pred, (g.heads, g.key_dim, g.value_dim));
    for (i, &dalpha) in r.alpha.iter().enumerate() {
        let (ch, head) = (i % hk, (i % hk) / g.key_dim);
        let ddecay = dalpha * c.alpha[i];
        grad[off[11] + head] += ddecay * c.decay[i];
        let du = -p[off[11] + head].exp() * ddecay * sigmoid(c.u[i]);
        grad[off[12] + ch] += du;
        dpre[5][i] = du;
        dpre[3][i] = r.erase[i] * c.erase[i] * (1.0 - c.erase[i]);
    }
    for ((d, &dw), &w) in dpre[4].iter_mut().zip(&r.write).zip(&c.write) {
        *d = dw * w * (1.0 - w);
    }
    let (mut dqa, mut dka) = (vec![0.0; rows * hk], vec![0.0; rows * hk]);
    normalize_backward(&r.q, &c.qa, &c.qn, None, g.key_dim, false, &mut dqa, None);
    normalize_backward(&r.k, &c.ka, &c.kn, None, g.key_dim, false, &mut dka, None);
    let dconv = [
        dqa.iter().zip(&c.conv[0]).map(|(a, &z)| a * silu_grad(z)).collect::<Vec<f64>>(),
        dka.iter().zip(&c.conv[1]).map(|(a, &z)| a * silu_grad(z)).collect(),
        r.v.iter().zip(&c.conv[2]).map(|(a, &z)| a * silu_grad(z)).collect(),
    ];
    for i in 0..3 {
        let taps = w[i] * g.conv;
        conv_backward(&dconv[i], &c.pre[i], &p[off[8 + i]..][..taps], &c.pred, g.conv, &mut dpre[i], &mut grad[off[8 + i]..][..taps]);
    }
    let mut dx = vec![0.0; rows * d];
    for i in 0..PROJECTIONS {
        matmul_backward(&dpre[i], x, &p[off[i]..][..d * w[i]], (rows, d, w[i]), &mut dx, &mut grad[off[i]..][..d * w[i]]);
    }
    dx
}
