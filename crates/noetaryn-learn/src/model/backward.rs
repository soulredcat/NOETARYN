// SPDX-License-Identifier: Apache-2.0
//! CPU forward and hand-derived backward pass over one training window.

use crate::compute::cpu::kernels::{
    axpy, dot, gelu_grad, layernorm_backward, matmul_acc, matmul_at_acc, matmul_bt_acc, sum_rows_acc,
};

use super::*;
use crate::training::{StepBatch, IGNORE_TARGET};

/// Forward and backward for one training window: predicts `window[t+1]`
/// from `window[..=t]`. Gradients of `loss_scale · Σ NLL` are added to `g`.
/// Returns summed NLL and the number of predictions. Ignored targets retain
/// their input context and contribute no direct output-head gradient.
pub fn forward_backward(layout: &Layout, p: &[f32], g: &mut [f32], ws: &mut Workspace, window: &[u32], targets: Option<&[u32]>, loss_scale: f32) -> (f64, usize) {
    forward_backward_window(layout, p, g, ws, StepBatch { windows: window, targets, slots: None }, loss_scale)
}

pub(crate) fn forward_backward_window(layout: &Layout, p: &[f32], g: &mut [f32], ws: &mut Workspace, batch: StepBatch<'_>, loss_scale: f32) -> (f64, usize) {
    let (window, targets) = (batch.windows, batch.targets);
    let c = layout.config;
    let n = window.len() - 1;
    let tokens = &window[..n];
    super::forward::forward_slots(layout, p, ws, tokens, batch.slots);
    let (d, h, hd, ff, v) = (c.d_model, c.n_head, c.head_dim(), c.d_ff, c.vocab);
    let (td, d3) = (n * d, 3 * d);
    let scale = 1.0 / (hd as f32).sqrt();

    // Output head (tied embeddings).
    let logits = &mut ws.logits[..n * v];
    logits.fill(0.0);
    matmul_bt_acc(logits, &ws.lnf[..td], &p[layout.tok..][..v * d], n, v, d);
    let mut nll = 0f64;
    let mut count = 0;
    let targets = targets.unwrap_or(&window[1..]);
    for t in 0..n {
        let row = &mut logits[t * v..(t + 1) * v];
        let target = targets[t];
        if target == IGNORE_TARGET {
            row.fill(0.0);
            continue;
        }
        let target = target as usize;
        count += 1;
        nll += log_softmax_nll(row, target);
        row[target] -= 1.0;
        for r in row.iter_mut() {
            *r *= loss_scale;
        }
    }
    let dlnf = &mut ws.dln[..td];
    dlnf.fill(0.0);
    matmul_acc(dlnf, logits, &p[layout.tok..][..v * d], n, v, d);
    matmul_at_acc(&mut g[layout.tok..][..v * d], logits, &ws.lnf[..td], n, v, d);

    let dx = &mut ws.dx[..td];
    dx.fill(0.0);
    {
        let (gg, gb) = g[layout.lnf_g..].split_at_mut(d);
        layernorm_backward(dx, gg, &mut gb[..d], dlnf, &ws.x[c.n_layer * td..][..td], &p[layout.lnf_g..][..d], &ws.lnf_mean[..n], &ws.lnf_rstd[..n], n, d);
    }
    debug_assert_eq!(layout.lnf_b, layout.lnf_g + d);

    for (li, lo) in layout.layers.iter().enumerate().rev() {
        let xin = &ws.x[li * td..][..td];
        let xmid = &ws.xmid[li * td..][..td];
        let ln1 = &ws.ln1[li * td..][..td];
        let ln2 = &ws.ln2[li * td..][..td];
        let qkv = &ws.qkv[li * n * d3..][..n * d3];
        let att = &ws.att[li * h * n * n..][..h * n * n];
        let y = &ws.attn_y[li * td..][..td];
        let fc_pre = &ws.fc_pre[li * n * ff..][..n * ff];
        let fc_act = &ws.fc_act[li * n * ff..][..n * ff];

        // MLP branch: xout = xmid + gelu(ln2·W_fc + b_fc)·W_proj + b_proj
        let dxmid = &mut ws.dxmid[..td];
        dxmid.copy_from_slice(dx);
        sum_rows_acc(&mut g[lo.b_proj..][..d], dx, n, d);
        matmul_at_acc(&mut g[lo.w_proj..][..ff * d], fc_act, dx, n, ff, d);
        let dfc = &mut ws.dfc[..n * ff];
        dfc.fill(0.0);
        matmul_bt_acc(dfc, dx, &p[lo.w_proj..][..ff * d], n, ff, d);
        for (dv, &u) in dfc.iter_mut().zip(fc_pre) {
            *dv *= gelu_grad(u);
        }
        sum_rows_acc(&mut g[lo.b_fc..][..ff], dfc, n, ff);
        matmul_at_acc(&mut g[lo.w_fc..][..d * ff], ln2, dfc, n, d, ff);
        let dln = &mut ws.dln[..td];
        dln.fill(0.0);
        matmul_bt_acc(dln, dfc, &p[lo.w_fc..][..d * ff], n, d, ff);
        {
            let (gg, gb) = g[lo.ln2_g..].split_at_mut(d);
            layernorm_backward(dxmid, gg, &mut gb[..d], dln, xmid, &p[lo.ln2_g..][..d], &ws.ln2_mean[li * n..][..n], &ws.ln2_rstd[li * n..][..n], n, d);
        }

        // Attention branch: xmid = xin + attn(ln1)·W_o + b_o
        dx.copy_from_slice(dxmid);
        sum_rows_acc(&mut g[lo.b_o..][..d], dxmid, n, d);
        matmul_at_acc(&mut g[lo.w_o..][..d * d], y, dxmid, n, d, d);
        let dy = &mut ws.dy[..td];
        dy.fill(0.0);
        matmul_bt_acc(dy, dxmid, &p[lo.w_o..][..d * d], n, d, d);

        let dqkv = &mut ws.dqkv[..n * d3];
        dqkv.fill(0.0);
        let dp = &mut ws.dp[..n];
        for head in 0..h {
            for i in 0..n {
                let row = &att[(head * n + i) * n..][..n];
                let dyi = &dy[i * d + head * hd..][..hd];
                let mut sum_pdp = 0f32;
                for j in 0..=i {
                    dp[j] = dot(dyi, &qkv[j * d3 + 2 * d + head * hd..][..hd]);
                    sum_pdp += row[j] * dp[j];
                    axpy(&mut dqkv[j * d3 + 2 * d + head * hd..][..hd], row[j], dyi);
                }
                for j in 0..=i {
                    let ds = row[j] * (dp[j] - sum_pdp) * scale;
                    if ds != 0.0 {
                        axpy(&mut dqkv[i * d3 + head * hd..][..hd], ds, &qkv[j * d3 + d + head * hd..][..hd]);
                        axpy(&mut dqkv[j * d3 + d + head * hd..][..hd], ds, &qkv[i * d3 + head * hd..][..hd]);
                    }
                }
            }
        }
        sum_rows_acc(&mut g[lo.b_qkv..][..d3], dqkv, n, d3);
        matmul_at_acc(&mut g[lo.w_qkv..][..d * d3], ln1, dqkv, n, d, d3);
        let dln = &mut ws.dln[..td];
        dln.fill(0.0);
        matmul_bt_acc(dln, dqkv, &p[lo.w_qkv..][..d * d3], n, d, d3);
        {
            let (gg, gb) = g[lo.ln1_g..].split_at_mut(d);
            layernorm_backward(dx, gg, &mut gb[..d], dln, xin, &p[lo.ln1_g..][..d], &ws.ln1_mean[li * n..][..n], &ws.ln1_rstd[li * n..][..n], n, d);
        }
    }
    for (t, &tok) in tokens.iter().enumerate() {
        let row = &ws.dx[t * d..(t + 1) * d];
        axpy(&mut g[layout.tok + tok as usize * d..][..d], 1.0, row);
        axpy(&mut g[layout.pos + ws.slots[t].pos as usize * d..][..d], 1.0, row);
    }
    (nll, count)
}
