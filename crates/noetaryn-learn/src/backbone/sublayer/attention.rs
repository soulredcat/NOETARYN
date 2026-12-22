// SPDX-License-Identifier: Apache-2.0
//! Gated grouped-query attention: query heads share key/value heads, q and k
//! are RMS-normalized per head (QK-Norm), RoPE mixers rotate them by slot
//! position and attend within a window, NoPE mixers attend over the whole
//! causal context, and a query-dependent sigmoid gates the attention output
//! per head element (Qiu et al., arXiv 2505.06708).

use crate::backbone::AttentionShape;
use crate::model::Slot;

use super::super::ops::{matmul, matmul_backward, normalize, normalize_backward, sigmoid, Normed};

pub(in crate::backbone) struct AttentionCache {
    q: Vec<f64>,
    k: Vec<f64>,
    qn: Normed,
    kn: Normed,
    qr: Vec<f64>,
    kr: Vec<f64>,
    v: Vec<f64>,
    gate: Vec<f64>,
    probs: Vec<f64>,
    y: Vec<f64>,
    gated: Vec<f64>,
}

/// Rotates each head's adjacent pairs by `sign · pos · base^(−2i/D)`.
fn rotate(x: &mut [f64], slots: &[Slot], heads: usize, dim: usize, base: f64, sign: f64) {
    for (t, slot) in slots.iter().enumerate() {
        for h in 0..heads {
            let row = &mut x[(t * heads + h) * dim..][..dim];
            for i in 0..dim / 2 {
                let angle = sign * f64::from(slot.pos) * base.powf(-2.0 * i as f64 / dim as f64);
                let (s, c) = angle.sin_cos();
                let (a, b) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = a * c - b * s;
                row[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

/// Whether query `i` attends to key `j`.
fn visible(slots: &[Slot], i: usize, j: usize, window: Option<usize>) -> bool {
    j <= i && slots[i].sees(j) && window.is_none_or(|w| i64::from(slots[i].pos) - i64::from(slots[j].pos) < w as i64)
}

/// Forward of one sequence `x` (`rows × d`). `off`: `w_q`, `w_k`, `w_v`,
/// `w_gate`, `w_o`, `q_norm.g`, `k_norm.g`.
pub(in crate::backbone) fn attention(p: &[f64], off: &[usize], x: &[f64], slots: &[Slot], a: AttentionShape, rope: bool, d: usize) -> (Vec<f64>, AttentionCache) {
    let (rows, dim, heads, kvh) = (x.len() / d, a.head_dim, a.heads, a.kv_heads);
    let (hq, hkv, group) = (heads * dim, kvh * dim, heads / kvh);
    let q = matmul(x, &p[off[0]..][..d * hq], rows, d, hq);
    let k = matmul(x, &p[off[1]..][..d * hkv], rows, d, hkv);
    let v = matmul(x, &p[off[2]..][..d * hkv], rows, d, hkv);
    let gate = matmul(x, &p[off[3]..][..d * hq], rows, d, hq);
    let qn = normalize(&q, Some(&p[off[5]..][..dim]), dim, true);
    let kn = normalize(&k, Some(&p[off[6]..][..dim]), dim, true);
    let (mut qr, mut kr) = (qn.y.clone(), kn.y.clone());
    if rope {
        rotate(&mut qr, slots, heads, dim, a.rope_base, 1.0);
        rotate(&mut kr, slots, kvh, dim, a.rope_base, 1.0);
    }
    let window = rope.then_some(a.window);
    let scale = 1.0 / (dim as f64).sqrt();
    let mut probs = vec![0.0; heads * rows * rows];
    let mut y = vec![0.0; rows * hq];
    for h in 0..heads {
        let kvo = (h / group) * dim;
        for i in 0..rows {
            let row = &mut probs[(h * rows + i) * rows..][..rows];
            let qi = &qr[i * hq + h * dim..][..dim];
            let mut max = f64::NEG_INFINITY;
            for j in (0..=i).filter(|&j| visible(slots, i, j, window)) {
                row[j] = qi.iter().zip(&kr[j * hkv + kvo..][..dim]).map(|(a, b)| a * b).sum::<f64>() * scale;
                max = max.max(row[j]);
            }
            let mut sum = 0.0;
            for j in (0..=i).filter(|&j| visible(slots, i, j, window)) {
                row[j] = (row[j] - max).exp();
                sum += row[j];
            }
            for j in (0..=i).filter(|&j| visible(slots, i, j, window)) {
                row[j] /= sum;
                for (o, vv) in y[i * hq + h * dim..][..dim].iter_mut().zip(&v[j * hkv + kvo..][..dim]) {
                    *o += row[j] * vv;
                }
            }
        }
    }
    let gated: Vec<f64> = y.iter().zip(&gate).map(|(y, g)| y * sigmoid(*g)).collect();
    let out = matmul(&gated, &p[off[4]..][..hq * d], rows, hq, d);
    (out, AttentionCache { q, k, qn, kn, qr, kr, v, gate, probs, y, gated })
}

/// Adjoint of [`attention`]: adds parameter gradients into `g`, returns `dx`.
#[allow(clippy::too_many_arguments)]
pub(in crate::backbone) fn attention_backward(dout: &[f64], p: &[f64], off: &[usize], x: &[f64], slots: &[Slot], a: AttentionShape, rope: bool, d: usize, c: &AttentionCache, g: &mut [f64]) -> Vec<f64> {
    let (rows, dim, heads, kvh) = (x.len() / d, a.head_dim, a.heads, a.kv_heads);
    let (hq, hkv, group) = (heads * dim, kvh * dim, heads / kvh);
    let mut dgated = vec![0.0; rows * hq];
    matmul_backward(dout, &c.gated, &p[off[4]..][..hq * d], (rows, hq, d), &mut dgated, &mut g[off[4]..][..hq * d]);
    let mut dgate = vec![0.0; rows * hq];
    let mut dy = vec![0.0; rows * hq];
    for i in 0..rows * hq {
        let s = sigmoid(c.gate[i]);
        dy[i] = dgated[i] * s;
        dgate[i] = dgated[i] * c.y[i] * s * (1.0 - s);
    }
    let window = rope.then_some(a.window);
    let scale = 1.0 / (dim as f64).sqrt();
    let (mut dqr, mut dkr, mut dv) = (vec![0.0; rows * hq], vec![0.0; rows * hkv], vec![0.0; rows * hkv]);
    let mut dprob = vec![0.0; rows];
    for h in 0..heads {
        let kvo = (h / group) * dim;
        for i in 0..rows {
            let row = &c.probs[(h * rows + i) * rows..][..rows];
            let dyi = &dy[i * hq + h * dim..][..dim];
            let mut mean = 0.0;
            for j in (0..=i).filter(|&j| visible(slots, i, j, window)) {
                dprob[j] = dyi.iter().zip(&c.v[j * hkv + kvo..][..dim]).map(|(a, b)| a * b).sum();
                mean += row[j] * dprob[j];
                for (o, gy) in dv[j * hkv + kvo..][..dim].iter_mut().zip(dyi) {
                    *o += row[j] * gy;
                }
            }
            for j in (0..=i).filter(|&j| visible(slots, i, j, window)) {
                let ds = row[j] * (dprob[j] - mean) * scale;
                for e in 0..dim {
                    dqr[i * hq + h * dim + e] += ds * c.kr[j * hkv + kvo + e];
                    dkr[j * hkv + kvo + e] += ds * c.qr[i * hq + h * dim + e];
                }
            }
        }
    }
    if rope {
        rotate(&mut dqr, slots, heads, dim, a.rope_base, -1.0);
        rotate(&mut dkr, slots, kvh, dim, a.rope_base, -1.0);
    }
    let (mut dq, mut dk) = (vec![0.0; rows * hq], vec![0.0; rows * hkv]);
    let (gq, rest) = g[off[5]..].split_at_mut(off[6] - off[5]);
    normalize_backward(&dqr, &c.q, &c.qn, Some(&p[off[5]..][..dim]), dim, true, &mut dq, Some(&mut gq[..dim]));
    normalize_backward(&dkr, &c.k, &c.kn, Some(&p[off[6]..][..dim]), dim, true, &mut dk, Some(&mut rest[..dim]));
    let mut dx = vec![0.0; rows * d];
    for (i, (dz, width)) in [(&dq, hq), (&dk, hkv), (&dv, hkv), (&dgate, hq)].into_iter().enumerate() {
        matmul_backward(dz, x, &p[off[i]..][..d * width], (rows, d, width), &mut dx, &mut g[off[i]..][..d * width]);
    }
    dx
}
