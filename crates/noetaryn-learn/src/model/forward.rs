// SPDX-License-Identifier: Apache-2.0
//! CPU forward pass, sequence likelihood and greedy generation.

use crate::compute::cpu::kernels::{
    axpy, dot, gelu, layernorm, matmul_acc,
};

use super::*;

/// Forward pass through the final LayerNorm for `tokens` (length ≤ ctx).
pub fn forward(layout: &Layout, p: &[f32], ws: &mut Workspace, tokens: &[u32]) {
    forward_slots(layout, p, ws, tokens, None)
}

/// The same forward pass with explicit relative positions and attention holes.
pub(super) fn forward_slots(layout: &Layout, p: &[f32], ws: &mut Workspace, tokens: &[u32], slots: Option<&[Slot]>) {
    let c = layout.config;
    let (n, d, h, hd, ff) = (tokens.len(), c.d_model, c.n_head, c.head_dim(), c.d_ff);
    assert!(n > 0 && n <= c.ctx, "sequence length {n} outside 1..={}", c.ctx);
    let (td, d3) = (n * d, 3 * d);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut tracer = Tracer::new(c.steps);
    for (t, &tok) in tokens.iter().enumerate() {
        ws.slots[t] = slots.map_or_else(|| tracer.push(tok), |s| s[t]);
        let e = &p[layout.tok + tok as usize * d..][..d];
        let pe = &p[layout.pos + ws.slots[t].pos as usize * d..][..d];
        for j in 0..d {
            ws.x[t * d + j] = e[j] + pe[j];
        }
    }
    for (li, lo) in layout.layers.iter().enumerate() {
        let (lower, upper) = ws.x.split_at_mut((li + 1) * td);
        let xin = &lower[li * td..];
        let xout = &mut upper[..td];
        let ln1 = &mut ws.ln1[li * td..][..td];
        layernorm(ln1, &mut ws.ln1_mean[li * n..][..n], &mut ws.ln1_rstd[li * n..][..n], xin, &p[lo.ln1_g..][..d], &p[lo.ln1_b..][..d], n, d);

        let qkv = &mut ws.qkv[li * n * d3..][..n * d3];
        for t in 0..n {
            qkv[t * d3..(t + 1) * d3].copy_from_slice(&p[lo.b_qkv..][..d3]);
        }
        matmul_acc(qkv, ln1, &p[lo.w_qkv..][..d * d3], n, d, d3);

        let att = &mut ws.att[li * h * n * n..][..h * n * n];
        let y = &mut ws.attn_y[li * td..][..td];
        y.fill(0.0);
        for head in 0..h {
            for i in 0..n {
                let q = &qkv[i * d3 + head * hd..][..hd];
                let row = &mut att[(head * n + i) * n..][..n];
                let slot = ws.slots[i];
                let mut max = f32::NEG_INFINITY;
                for j in (0..=i).filter(|&j| slot.sees(j)) {
                    let s = dot(q, &qkv[j * d3 + d + head * hd..][..hd]) * scale;
                    row[j] = s;
                    max = max.max(s);
                }
                let mut sum = 0f32;
                for (j, r) in row[..=i].iter_mut().enumerate() {
                    if slot.sees(j) {
                        *r = (*r - max).exp();
                        sum += *r;
                    } else {
                        *r = 0.0;
                    }
                }
                let inv = 1.0 / sum;
                for r in &mut row[..=i] {
                    *r *= inv;
                }
                row[i + 1..].fill(0.0);
                let yi = &mut y[i * d + head * hd..][..hd];
                for j in (0..=i).filter(|&j| slot.sees(j)) {
                    axpy(yi, row[j], &qkv[j * d3 + 2 * d + head * hd..][..hd]);
                }
            }
        }
        let xmid = &mut ws.xmid[li * td..][..td];
        xmid.copy_from_slice(xin);
        for t in 0..n {
            axpy(&mut xmid[t * d..(t + 1) * d], 1.0, &p[lo.b_o..][..d]);
        }
        matmul_acc(xmid, y, &p[lo.w_o..][..d * d], n, d, d);

        let ln2 = &mut ws.ln2[li * td..][..td];
        layernorm(ln2, &mut ws.ln2_mean[li * n..][..n], &mut ws.ln2_rstd[li * n..][..n], xmid, &p[lo.ln2_g..][..d], &p[lo.ln2_b..][..d], n, d);
        let fc_pre = &mut ws.fc_pre[li * n * ff..][..n * ff];
        for t in 0..n {
            fc_pre[t * ff..(t + 1) * ff].copy_from_slice(&p[lo.b_fc..][..ff]);
        }
        matmul_acc(fc_pre, ln2, &p[lo.w_fc..][..d * ff], n, d, ff);
        let fc_act = &mut ws.fc_act[li * n * ff..][..n * ff];
        for (a, &u) in fc_act.iter_mut().zip(fc_pre.iter()) {
            *a = gelu(u);
        }
        xout.copy_from_slice(xmid);
        for t in 0..n {
            axpy(&mut xout[t * d..(t + 1) * d], 1.0, &p[lo.b_proj..][..d]);
        }
        matmul_acc(xout, fc_act, &p[lo.w_proj..][..ff * d], n, ff, d);
    }
    let last = &ws.x[c.n_layer * td..][..td];
    layernorm(&mut ws.lnf[..td], &mut ws.lnf_mean[..n], &mut ws.lnf_rstd[..n], last, &p[layout.lnf_g..][..d], &p[layout.lnf_b..][..d], n, d);
}

/// Logits of position `t` after [`forward`] (written into `out`).
pub fn logits_at(layout: &Layout, p: &[f32], ws: &Workspace, t: usize, out: &mut [f32]) {
    let d = layout.config.d_model;
    let h = &ws.lnf[t * d..(t + 1) * d];
    for (v, o) in out.iter_mut().enumerate() {
        *o = dot(h, &p[layout.tok + v * d..][..d]);
    }
}

pub(super) fn log_softmax_nll(row: &mut [f32], target: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for r in row.iter_mut() {
        *r = (*r - max).exp();
        sum += f64::from(*r);
    }
    let inv = (1.0 / sum) as f32;
    for r in row.iter_mut() {
        *r *= inv;
    }
    -(f64::from(row[target]).max(1e-30)).ln()
}

/// Summed next-token negative log-likelihood (nats) of `tokens`, scoring the
/// predictions of tokens at positions `>= score_from` (≥ 1).
pub fn sequence_nll(layout: &Layout, p: &[f32], ws: &mut Workspace, tokens: &[u32], score_from: usize) -> (f64, usize) {
    let n = tokens.len();
    if n < 2 {
        return (0.0, 0);
    }
    forward(layout, p, ws, &tokens[..n - 1]);
    let v = layout.config.vocab;
    let mut row = vec![0f32; v];
    let (mut nll, mut count) = (0f64, 0usize);
    for t in score_from.max(1) - 1..n - 1 {
        logits_at(layout, p, ws, t, &mut row);
        nll += log_softmax_nll(&mut row, tokens[t + 1] as usize);
        count += 1;
    }
    (nll, count)
}

/// Greedy continuation of `prompt` until `stop` or `max_new` tokens.
pub fn generate_greedy(layout: &Layout, p: &[f32], ws: &mut Workspace, prompt: &[u32], max_new: usize, stop: u32) -> Vec<u32> {
    let mut seq = prompt.to_vec();
    let mut out = Vec::new();
    let mut row = vec![0f32; layout.config.vocab];
    for _ in 0..max_new {
        if seq.len() > layout.config.ctx {
            break;
        }
        forward(layout, p, ws, &seq);
        logits_at(layout, p, ws, seq.len() - 1, &mut row);
        let next = row.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
        if next == stop {
            break;
        }
        out.push(next);
        seq.push(next);
    }
    out
}
