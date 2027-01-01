// SPDX-License-Identifier: Apache-2.0
//! f64 primitives of the backbone's CPU reference: matrix products with
//! their adjoints, RMS and L2 normalization, and the scalar nonlinearities.

pub(super) const EPS: f64 = 1e-6;

pub(super) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// ln(1 + e^x), without overflow.
pub(super) fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub(super) fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

pub(super) fn silu_grad(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// `x W` for `x` of `n × k` and `W` of `k × m` (`[in][out]`).
pub(super) fn matmul(x: &[f64], w: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut y = vec![0.0; n * m];
    for (xr, yr) in x.chunks_exact(k).zip(y.chunks_exact_mut(m)) {
        for (&a, wr) in xr.iter().zip(w.chunks_exact(m)) {
            for (o, &b) in yr.iter_mut().zip(wr) {
                *o += a * b;
            }
        }
    }
    y
}

/// Adjoint of [`matmul`]: `dx += dy Wᵀ` and `dW += xᵀ dy`.
pub(super) fn matmul_backward(dy: &[f64], x: &[f64], w: &[f64], (n, k, m): (usize, usize, usize), dx: &mut [f64], dw: &mut [f64]) {
    for r in 0..n {
        let (dyr, xr) = (&dy[r * m..(r + 1) * m], &x[r * k..(r + 1) * k]);
        for i in 0..k {
            let wr = &w[i * m..(i + 1) * m];
            dx[r * k + i] += dyr.iter().zip(wr).map(|(a, b)| a * b).sum::<f64>();
            for (g, &a) in dw[i * m..(i + 1) * m].iter_mut().zip(dyr) {
                *g += xr[i] * a;
            }
        }
    }
}

/// Rows divided by their root mean square (`mean`) or their L2 norm, then
/// scaled by `gain`. Keeps the inverse norms for the adjoint.
pub(super) struct Normed {
    pub y: Vec<f64>,
    pub inv: Vec<f64>,
}

pub(super) fn normalize(x: &[f64], gain: Option<&[f64]>, d: usize, mean: bool) -> Normed {
    let div = if mean { d as f64 } else { 1.0 };
    let mut y = vec![0.0; x.len()];
    let inv: Vec<f64> = x
        .chunks_exact(d)
        .zip(y.chunks_exact_mut(d))
        .map(|(xr, yr)| {
            let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f64>() / div + EPS).sqrt();
            for (i, (o, &v)) in yr.iter_mut().zip(xr).enumerate() {
                *o = v * inv * gain.map_or(1.0, |g| g[i]);
            }
            inv
        })
        .collect();
    Normed { y, inv }
}

/// Adjoint of [`normalize`], adding into `dx` and `dgain`.
#[allow(clippy::too_many_arguments)]
pub(super) fn normalize_backward(dy: &[f64], x: &[f64], n: &Normed, gain: Option<&[f64]>, d: usize, mean: bool, dx: &mut [f64], mut dgain: Option<&mut [f64]>) {
    let div = if mean { d as f64 } else { 1.0 };
    for (r, &inv) in n.inv.iter().enumerate() {
        let (dyr, xr) = (&dy[r * d..(r + 1) * d], &x[r * d..(r + 1) * d]);
        let gd = |i: usize| dyr[i] * gain.map_or(1.0, |g| g[i]);
        let dot: f64 = (0..d).map(|i| gd(i) * xr[i]).sum();
        let k = inv * inv * inv * dot / div;
        for i in 0..d {
            dx[r * d + i] += inv * gd(i) - xr[i] * k;
            if let Some(g) = dgain.as_deref_mut() {
                g[i] += dyr[i] * xr[i] * inv;
            }
        }
    }
}
