// SPDX-License-Identifier: Apache-2.0
//! Attention Residuals (Kimi Team, arXiv 2603.15031): a sublayer's input is
//! a softmax mixture over the stack's earlier outputs, weighted by a learned
//! pseudo-query against each output's RMS-normalized rows.

use super::super::ops::{normalize, normalize_backward, Normed};

/// One output of the stack and its RMS-normalized rows, the keys of later
/// depth mixtures.
pub(in crate::backbone) struct Source {
    pub v: Vec<f64>,
    key: Normed,
}

impl Source {
    pub fn new(v: Vec<f64>, d: usize) -> Self {
        let key = normalize(&v, None, d, true);
        Self { v, key }
    }
}

/// Gradient accumulators of one source: its value and its keys.
pub(in crate::backbone) struct SourceGrad {
    pub dv: Vec<f64>,
    dkey: Vec<f64>,
}

impl SourceGrad {
    pub fn new(len: usize) -> Self {
        Self { dv: vec![0.0; len], dkey: vec![0.0; len] }
    }

    /// Moves the key gradient into the value gradient. Call once, after every
    /// mixture that reads the source has run its adjoint.
    pub fn settle(&mut self, source: &Source, d: usize) {
        normalize_backward(&self.dkey, &source.v, &source.key, None, d, true, &mut self.dv, None);
        self.dkey.fill(0.0);
    }
}

/// `h_t = Σ_i softmax_i(w · key_i[t]) v_i[t]`; returns `h` and the weights
/// (`rows × sources`).
pub(in crate::backbone) fn depth_mix(w: &[f64], sources: &[Source], d: usize) -> (Vec<f64>, Vec<f64>) {
    let (rows, m) = (sources[0].v.len() / d, sources.len());
    let mut h = vec![0.0; rows * d];
    let mut alpha = vec![0.0; rows * m];
    for t in 0..rows {
        let a = &mut alpha[t * m..(t + 1) * m];
        for (ai, s) in a.iter_mut().zip(sources) {
            *ai = s.key.y[t * d..(t + 1) * d].iter().zip(w).map(|(k, w)| k * w).sum();
        }
        let max = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for ai in a.iter_mut() {
            *ai = (*ai - max).exp();
            sum += *ai;
        }
        for (ai, s) in a.iter_mut().zip(sources) {
            *ai /= sum;
            for (o, v) in h[t * d..(t + 1) * d].iter_mut().zip(&s.v[t * d..(t + 1) * d]) {
                *o += *ai * v;
            }
        }
    }
    (h, alpha)
}

/// Adjoint of [`depth_mix`].
pub(in crate::backbone) fn depth_mix_backward(dh: &[f64], w: &[f64], sources: &[Source], alpha: &[f64], d: usize, dw: &mut [f64], grads: &mut [SourceGrad]) {
    let (rows, m) = (dh.len() / d, sources.len());
    let mut da = vec![0.0; m];
    for t in 0..rows {
        let (a, dht) = (&alpha[t * m..(t + 1) * m], &dh[t * d..(t + 1) * d]);
        for (dai, s) in da.iter_mut().zip(sources) {
            *dai = dht.iter().zip(&s.v[t * d..(t + 1) * d]).map(|(x, y)| x * y).sum();
        }
        let mean: f64 = a.iter().zip(&da).map(|(x, y)| x * y).sum();
        for i in 0..m {
            let ds = a[i] * (da[i] - mean);
            let (s, g) = (&sources[i], &mut grads[i]);
            for j in 0..d {
                dw[j] += ds * s.key.y[t * d + j];
                g.dkey[t * d + j] += ds * w[j];
                g.dv[t * d + j] += a[i] * dht[j];
            }
        }
    }
}
