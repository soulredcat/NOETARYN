// SPDX-License-Identifier: Apache-2.0
//! Adaptive SwiGLU: `(Swish_β(x W_g) ⊙ x W_u) W_d` with `Swish_β(a) =
//! a · σ(β a)` and a learned β per hidden channel.

use super::super::ops::{matmul, matmul_backward, sigmoid};

pub(in crate::backbone) struct FfnCache {
    gate: Vec<f64>,
    up: Vec<f64>,
    hidden: Vec<f64>,
}

/// Forward of one sequence `x` (`rows × d`); `off` holds the offsets of
/// `w_gate`, `w_up`, `w_down` and `beta`.
pub(in crate::backbone) fn ffn(p: &[f64], off: [usize; 4], x: &[f64], d: usize, f: usize) -> (Vec<f64>, FfnCache) {
    let rows = x.len() / d;
    let gate = matmul(x, &p[off[0]..][..d * f], rows, d, f);
    let up = matmul(x, &p[off[1]..][..d * f], rows, d, f);
    let beta = &p[off[3]..][..f];
    let hidden: Vec<f64> = gate.iter().zip(&up).enumerate().map(|(i, (&a, &b))| a * sigmoid(beta[i % f] * a) * b).collect();
    let y = matmul(&hidden, &p[off[2]..][..f * d], rows, f, d);
    (y, FfnCache { gate, up, hidden })
}

/// Adjoint of [`ffn`]: adds parameter gradients into `g`, returns `dx`.
pub(in crate::backbone) fn ffn_backward(dy: &[f64], p: &[f64], off: [usize; 4], x: &[f64], c: &FfnCache, (d, f): (usize, usize), g: &mut [f64]) -> Vec<f64> {
    let rows = x.len() / d;
    let mut dhidden = vec![0.0; rows * f];
    matmul_backward(dy, &c.hidden, &p[off[2]..][..f * d], (rows, f, d), &mut dhidden, &mut g[off[2]..][..f * d]);
    let mut dgate = vec![0.0; rows * f];
    let mut dup = vec![0.0; rows * f];
    for i in 0..rows * f {
        let (a, b, beta) = (c.gate[i], c.up[i], p[off[3] + i % f]);
        let s = sigmoid(beta * a);
        let dact = dhidden[i] * b;
        dup[i] = dhidden[i] * a * s;
        dgate[i] = dact * (s + beta * a * s * (1.0 - s));
        g[off[3] + i % f] += dact * a * a * s * (1.0 - s);
    }
    let mut dx = vec![0.0; rows * d];
    matmul_backward(&dgate, x, &p[off[0]..][..d * f], (rows, d, f), &mut dx, &mut g[off[0]..][..d * f]);
    matmul_backward(&dup, x, &p[off[1]..][..d * f], (rows, d, f), &mut dx, &mut g[off[1]..][..d * f]);
    dx
}
