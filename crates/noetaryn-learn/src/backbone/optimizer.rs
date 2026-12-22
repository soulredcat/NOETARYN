// SPDX-License-Identifier: Apache-2.0
//! The Muon/AdamW hybrid optimizer of the backbone (docs/architecture/BACKBONE.md),
//! as the CPU reference of its update.
//! - Muon (Jordan et al., 2024; Kimi Team, arXiv 2502.16982) updates the
//!   projection matrices inside the blocks: Nesterov momentum, Newton–Schulz
//!   orthogonalization, and an update scaled by `0.2 · sqrt(max(m, n))` so
//!   that its RMS matches AdamW's.
//! - AdamW updates everything else.
//!
//! Both share the global-norm clip, the learning rate and the decoupled
//! weight decay, which applies to the tensors the layout marks for decay:
//! the projection matrices and the tied embedding.

use serde::{Deserialize, Serialize};

use crate::training::TrainState;

use super::BackboneLayout;

/// Coefficients of the quintic Newton–Schulz iteration
/// `X ← aX + (bA + cA²)X` with `A = XXᵀ`.
pub const NEWTON_SCHULZ: [f64; 3] = [3.4445, -4.7750, 2.0315];

/// Hyperparameters of the hybrid update; the learning rate comes per step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hybrid {
    /// Muon's Nesterov momentum.
    pub momentum: f32,
    pub newton_schulz_steps: usize,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
}

impl Default for Hybrid {
    fn default() -> Self {
        Self { momentum: 0.95, newton_schulz_steps: 5, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, grad_clip: 1.0 }
    }
}

/// How one tensor is updated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// A `rows × cols` projection matrix inside a block.
    Muon { rows: usize, cols: usize },
    AdamW { decay: bool },
}

impl BackboneLayout {
    /// The update rule of every tensor, in layout order.
    pub fn rules(&self) -> Vec<Rule> {
        self.tensors
            .iter()
            .map(|t| match t.shape[..] {
                [rows, cols] if t.decay && t.offset != self.tok => Rule::Muon { rows, cols },
                _ => Rule::AdamW { decay: t.decay },
            })
            .collect()
    }
}

/// Orthogonalizes `x` (`rows × cols`, row-major) by `steps` Newton–Schulz
/// iterations on its Frobenius-normalized value. The iteration runs on the
/// orientation whose Gram matrix is smaller and acts on each singular value
/// alone: `σ ← aσ + bσ³ + cσ⁵`.
pub fn newton_schulz(x: &[f64], rows: usize, cols: usize, steps: usize) -> Vec<f64> {
    let wide = rows <= cols;
    let (r, c) = if wide { (rows, cols) } else { (cols, rows) };
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-7;
    let mut m: Vec<f64> = if wide { x.iter().map(|v| v / norm).collect() } else { transpose(x, rows, cols).iter().map(|v| v / norm).collect() };
    let [a, b, cc] = NEWTON_SCHULZ;
    for _ in 0..steps {
        let gram = product(&m, &transpose(&m, r, c), r, c, r);
        let square = product(&gram, &gram, r, r, r);
        let poly: Vec<f64> = gram.iter().zip(&square).map(|(g, s)| b * g + cc * s).collect();
        let mixed = product(&poly, &m, r, r, c);
        for (v, w) in m.iter_mut().zip(&mixed) {
            *v = a * *v + w;
        }
    }
    if wide {
        m
    } else {
        transpose(&m, cols, rows)
    }
}

fn transpose(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols * rows).map(|i| x[(i % rows) * cols + i / rows]).collect()
}

/// `x y` for `x` of `n × k` and `y` of `k × m`.
fn product(x: &[f64], y: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for l in 0..k {
            let a = x[i * k + l];
            for (o, &b) in out[i * m..(i + 1) * m].iter_mut().zip(&y[l * m..(l + 1) * m]) {
                *o += a * b;
            }
        }
    }
    out
}

/// One hybrid update of `state` from `grad` at learning rate `lr`, with
/// AdamW bias correction for `state.step` (not advanced here). Muon keeps
/// its momentum in `state.m`; it does not use `state.v`. Returns the
/// pre-clip gradient norm.
pub fn update(cfg: &Hybrid, layout: &BackboneLayout, grad: &[f32], state: &mut TrainState, lr: f32) -> f64 {
    let grad_norm = grad.iter().map(|&g| f64::from(g) * f64::from(g)).sum::<f64>().sqrt();
    let clip = if grad_norm > f64::from(cfg.grad_clip) { f64::from(cfg.grad_clip) / grad_norm } else { 1.0 };
    let t = (state.step + 1) as i32;
    let (beta1, beta2) = (f64::from(cfg.beta1), f64::from(cfg.beta2));
    let (bc1, bc2) = (1.0 - beta1.powi(t), 1.0 - beta2.powi(t));
    let (lr, wd, mu) = (f64::from(lr), f64::from(cfg.weight_decay), f64::from(cfg.momentum));
    for (spec, rule) in layout.tensors.iter().zip(layout.rules()) {
        let span = spec.offset..spec.offset + spec.len();
        let (p, m, v, g) = (&mut state.params[span.clone()], &mut state.m[span.clone()], &mut state.v[span.clone()], &grad[span]);
        match rule {
            Rule::Muon { rows, cols } => {
                let nesterov: Vec<f64> = m
                    .iter_mut()
                    .zip(g)
                    .map(|(mi, &gi)| {
                        let gi = f64::from(gi) * clip;
                        let next = mu * f64::from(*mi) + gi;
                        *mi = next as f32;
                        gi + mu * next
                    })
                    .collect();
                let scale = 0.2 * (rows.max(cols) as f64).sqrt();
                let ortho = newton_schulz(&nesterov, rows, cols, cfg.newton_schulz_steps);
                for (pi, o) in p.iter_mut().zip(ortho) {
                    let w = f64::from(*pi);
                    *pi = (w - lr * (scale * o + wd * w)) as f32;
                }
            }
            Rule::AdamW { decay } => {
                for i in 0..p.len() {
                    let gi = f64::from(g[i]) * clip;
                    let mi = beta1 * f64::from(m[i]) + (1.0 - beta1) * gi;
                    let vi = beta2 * f64::from(v[i]) + (1.0 - beta2) * gi * gi;
                    (m[i], v[i]) = (mi as f32, vi as f32);
                    let w = f64::from(p[i]);
                    let step = (mi / bc1) / ((vi / bc2).sqrt() + f64::from(cfg.eps));
                    p[i] = (w - lr * (step + if decay { wd * w } else { 0.0 })) as f32;
                }
            }
        }
    }
    grad_norm
}
