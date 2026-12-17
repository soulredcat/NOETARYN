// SPDX-License-Identifier: Apache-2.0
//! Decoder-only transformer trained from random initialization: pre-LayerNorm
//! blocks, causal multi-head self-attention, tanh-GELU MLP, learned positions
//! and tied input/output embeddings. The backward pass is derived by hand and
//! checked against finite differences (tests below). Parameters are one flat
//! f32 buffer described by a [`Layout`]; weight matrices are stored
//! `[in][out]`. Losses accumulate in f64.

use serde::{Deserialize, Serialize};

use crate::kernels::{
    axpy, dot, gelu, gelu_grad, layernorm, layernorm_backward, matmul_acc, matmul_at_acc, matmul_bt_acc, sum_rows_acc,
};
use crate::rng::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub d_ff: usize,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<(), String> {
        let c = self;
        if [c.vocab, c.ctx, c.d_model, c.n_layer, c.n_head, c.d_ff].contains(&0) {
            return Err("model dimensions must be positive".into());
        }
        if c.d_model % c.n_head != 0 {
            return Err(format!("d_model {} is not divisible by n_head {}", c.d_model, c.n_head));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_head
    }

    /// Approximate training FLOPs per token (forward + backward ≈ 3× forward).
    pub fn train_flops_per_token(&self, layout: &Layout) -> f64 {
        let attn = 2.0 * self.n_layer as f64 * self.ctx as f64 * self.d_model as f64;
        6.0 * (layout.total as f64 - (self.ctx * self.d_model) as f64) + 3.0 * attn
    }
}

/// Offsets of one block's tensors in the flat parameter vector. Every
/// LayerNorm bias directly follows its gain.
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    pub ln1_g: usize,
    pub ln1_b: usize,
    pub w_qkv: usize,
    pub b_qkv: usize,
    pub w_o: usize,
    pub b_o: usize,
    pub ln2_g: usize,
    pub ln2_b: usize,
    pub w_fc: usize,
    pub b_fc: usize,
    pub w_proj: usize,
    pub b_proj: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    /// Receives weight decay (matrices and embeddings, not gains or biases).
    pub decay: bool,
}

impl TensorSpec {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub config: ModelConfig,
    pub tensors: Vec<TensorSpec>,
    pub total: usize,
    tok: usize,
    pos: usize,
    layers: Vec<LayerOffsets>,
    lnf_g: usize,
    lnf_b: usize,
}

impl Layout {
    pub fn new(config: ModelConfig) -> Self {
        let c = config;
        let (d, ff) = (c.d_model, c.d_ff);
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, decay: bool| -> usize {
            let offset = tensors.last().map_or(0, |t| t.offset + t.len());
            tensors.push(TensorSpec { name, shape, offset, decay });
            offset
        };
        let tok = add("tok_emb".into(), vec![c.vocab, d], true);
        let pos = add("pos_emb".into(), vec![c.ctx, d], true);
        let layers = (0..c.n_layer)
            .map(|l| LayerOffsets {
                ln1_g: add(format!("h.{l}.ln1.g"), vec![d], false),
                ln1_b: add(format!("h.{l}.ln1.b"), vec![d], false),
                w_qkv: add(format!("h.{l}.attn.w_qkv"), vec![d, 3 * d], true),
                b_qkv: add(format!("h.{l}.attn.b_qkv"), vec![3 * d], false),
                w_o: add(format!("h.{l}.attn.w_o"), vec![d, d], true),
                b_o: add(format!("h.{l}.attn.b_o"), vec![d], false),
                ln2_g: add(format!("h.{l}.ln2.g"), vec![d], false),
                ln2_b: add(format!("h.{l}.ln2.b"), vec![d], false),
                w_fc: add(format!("h.{l}.mlp.w_fc"), vec![d, ff], true),
                b_fc: add(format!("h.{l}.mlp.b_fc"), vec![ff], false),
                w_proj: add(format!("h.{l}.mlp.w_proj"), vec![ff, d], true),
                b_proj: add(format!("h.{l}.mlp.b_proj"), vec![d], false),
            })
            .collect();
        let lnf_g = add("lnf.g".into(), vec![d], false);
        let lnf_b = add("lnf.b".into(), vec![d], false);
        let total = tensors.last().map_or(0, |t| t.offset + t.len());
        Self { config, tensors, total, tok, pos, layers, lnf_g, lnf_b }
    }

    /// Offset of the token embedding (also the tied output projection).
    pub fn tok(&self) -> usize {
        self.tok
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn layers(&self) -> &[LayerOffsets] {
        &self.layers
    }

    /// Offset of the final LayerNorm gain (its bias follows).
    pub fn lnf_g(&self) -> usize {
        self.lnf_g
    }

    /// Per-parameter weight-decay factor: 1 for matrices and embeddings.
    pub fn decay_mask(&self) -> Vec<f32> {
        let mut mask = vec![0f32; self.total];
        for t in self.tensors.iter().filter(|t| t.decay) {
            mask[t.offset..t.offset + t.len()].fill(1.0);
        }
        mask
    }

    /// Random initialization: N(0, 0.02) for matrices and embeddings,
    /// residual output projections scaled by 1/sqrt(2·layers), gains 1,
    /// biases 0.
    pub fn init(&self, seed: u64) -> Vec<f32> {
        let mut p = vec![0f32; self.total];
        let mut rng = Rng::stream(seed, "init");
        let residual = 0.02 / (2.0 * self.config.n_layer as f64).sqrt();
        for t in &self.tensors {
            let slice = &mut p[t.offset..t.offset + t.len()];
            if t.name.ends_with(".g") {
                slice.fill(1.0);
            } else if t.shape.len() == 2 {
                let std = if t.name.ends_with("w_o") || t.name.ends_with("w_proj") { residual } else { 0.02 };
                for v in slice.iter_mut() {
                    *v = (rng.normal() * std) as f32;
                }
            }
        }
        p
    }
}

/// Activations of one sequence, kept for the backward pass. Sized for the
/// configured context; reused across sequences.
#[derive(Debug, Clone)]
pub struct Workspace {
    x: Vec<f32>,
    ln1: Vec<f32>,
    ln1_mean: Vec<f32>,
    ln1_rstd: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    attn_y: Vec<f32>,
    xmid: Vec<f32>,
    ln2: Vec<f32>,
    ln2_mean: Vec<f32>,
    ln2_rstd: Vec<f32>,
    fc_pre: Vec<f32>,
    fc_act: Vec<f32>,
    lnf: Vec<f32>,
    lnf_mean: Vec<f32>,
    lnf_rstd: Vec<f32>,
    logits: Vec<f32>,
    // backward scratch
    dx: Vec<f32>,
    dxmid: Vec<f32>,
    dln: Vec<f32>,
    dy: Vec<f32>,
    dqkv: Vec<f32>,
    dfc: Vec<f32>,
    dp: Vec<f32>,
}

impl Workspace {
    pub fn new(c: &ModelConfig) -> Self {
        let (t, d, l, h, ff, v) = (c.ctx, c.d_model, c.n_layer, c.n_head, c.d_ff, c.vocab);
        let z = |n: usize| vec![0f32; n];
        Self {
            x: z((l + 1) * t * d),
            ln1: z(l * t * d),
            ln1_mean: z(l * t),
            ln1_rstd: z(l * t),
            qkv: z(l * t * 3 * d),
            att: z(l * h * t * t),
            attn_y: z(l * t * d),
            xmid: z(l * t * d),
            ln2: z(l * t * d),
            ln2_mean: z(l * t),
            ln2_rstd: z(l * t),
            fc_pre: z(l * t * ff),
            fc_act: z(l * t * ff),
            lnf: z(t * d),
            lnf_mean: z(t),
            lnf_rstd: z(t),
            logits: z(t * v),
            dx: z(t * d),
            dxmid: z(t * d),
            dln: z(t * d),
            dy: z(t * d),
            dqkv: z(t * 3 * d),
            dfc: z(t * ff),
            dp: z(t),
        }
    }
}

/// Forward pass through the final LayerNorm for `tokens` (length ≤ ctx).
pub fn forward(layout: &Layout, p: &[f32], ws: &mut Workspace, tokens: &[u32]) {
    let c = layout.config;
    let (n, d, h, hd, ff) = (tokens.len(), c.d_model, c.n_head, c.head_dim(), c.d_ff);
    assert!(n > 0 && n <= c.ctx, "sequence length {n} outside 1..={}", c.ctx);
    let (td, d3) = (n * d, 3 * d);
    let scale = 1.0 / (hd as f32).sqrt();
    for (t, &tok) in tokens.iter().enumerate() {
        let e = &p[layout.tok + tok as usize * d..][..d];
        let pe = &p[layout.pos + t * d..][..d];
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
                let mut max = f32::NEG_INFINITY;
                for j in 0..=i {
                    let s = dot(q, &qkv[j * d3 + d + head * hd..][..hd]) * scale;
                    row[j] = s;
                    max = max.max(s);
                }
                let mut sum = 0f32;
                for r in &mut row[..=i] {
                    *r = (*r - max).exp();
                    sum += *r;
                }
                let inv = 1.0 / sum;
                for r in &mut row[..=i] {
                    *r *= inv;
                }
                row[i + 1..].fill(0.0);
                let yi = &mut y[i * d + head * hd..][..hd];
                for j in 0..=i {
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

fn log_softmax_nll(row: &mut [f32], target: usize) -> f64 {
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

/// Forward and backward for one training window: predicts `window[t+1]`
/// from `window[..=t]`. Gradients of `loss_scale · Σ NLL` are added to `g`.
/// Returns the summed NLL and the number of predictions.
pub fn forward_backward(layout: &Layout, p: &[f32], g: &mut [f32], ws: &mut Workspace, window: &[u32], loss_scale: f32) -> (f64, usize) {
    let c = layout.config;
    let n = window.len() - 1;
    let tokens = &window[..n];
    forward(layout, p, ws, tokens);
    let (d, h, hd, ff, v) = (c.d_model, c.n_head, c.head_dim(), c.d_ff, c.vocab);
    let (td, d3) = (n * d, 3 * d);
    let scale = 1.0 / (hd as f32).sqrt();

    // Output head (tied embeddings).
    let logits = &mut ws.logits[..n * v];
    logits.fill(0.0);
    matmul_bt_acc(logits, &ws.lnf[..td], &p[layout.tok..][..v * d], n, v, d);
    let mut nll = 0f64;
    for t in 0..n {
        let row = &mut logits[t * v..(t + 1) * v];
        let target = window[t + 1] as usize;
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
        axpy(&mut g[layout.pos + t * d..][..d], 1.0, row);
    }
    (nll, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (Layout, Vec<f32>, Vec<u32>) {
        let config = ModelConfig { vocab: 11, ctx: 7, d_model: 8, n_layer: 2, n_head: 2, d_ff: 16 };
        let layout = Layout::new(config);
        let mut p = layout.init(3);
        // Larger random values everywhere so every path carries gradient.
        let mut rng = Rng::new(9);
        for v in p.iter_mut() {
            *v += (rng.normal() * 0.3) as f32;
        }
        let window: Vec<u32> = (0..7).map(|_| rng.below(11) as u32).collect();
        (layout, p, window)
    }

    fn mean_loss(layout: &Layout, p: &[f32], window: &[u32]) -> f64 {
        let mut ws = Workspace::new(&layout.config);
        let mut g = vec![0f32; layout.total];
        let (nll, n) = forward_backward(layout, p, &mut g, &mut ws, window, 1.0);
        nll / n as f64
    }

    #[test]
    fn layout_is_contiguous_and_named() {
        let (layout, _, _) = tiny();
        let mut end = 0;
        for t in &layout.tensors {
            assert_eq!(t.offset, end);
            end += t.len();
        }
        assert_eq!(end, layout.total);
        assert_eq!(layout.tensors.first().unwrap().name, "tok_emb");
        assert_eq!(layout.tensors.last().unwrap().name, "lnf.b");
    }

    #[test]
    fn gradients_match_finite_differences() {
        let (layout, mut p, window) = tiny();
        let n = (window.len() - 1) as f32;
        let mut ws = Workspace::new(&layout.config);
        let mut g = vec![0f32; layout.total];
        forward_backward(&layout, &p, &mut g, &mut ws, &window, 1.0 / n);
        let mut rng = Rng::new(17);
        let mut checked = 0;
        for t in &layout.tensors {
            for _ in 0..6 {
                let i = t.offset + rng.index(t.len());
                let orig = p[i];
                let eps = 3e-3f32;
                p[i] = orig + eps;
                let up = mean_loss(&layout, &p, &window);
                p[i] = orig - eps;
                let down = mean_loss(&layout, &p, &window);
                p[i] = orig;
                let numeric = (up - down) / (2.0 * f64::from(eps));
                let analytic = f64::from(g[i]);
                let tol = 2e-2 * numeric.abs().max(analytic.abs()) + 3e-4;
                assert!((numeric - analytic).abs() <= tol, "{} [{}]: analytic {analytic} numeric {numeric}", t.name, i - t.offset);
                checked += 1;
            }
        }
        assert_eq!(checked, layout.tensors.len() * 6);
    }

    #[test]
    fn nll_paths_agree_and_generation_is_deterministic() {
        let (layout, p, window) = tiny();
        let mut ws = Workspace::new(&layout.config);
        let mut g = vec![0f32; layout.total];
        let (a, n) = forward_backward(&layout, &p, &mut g, &mut ws, &window, 1.0);
        let (b, m) = sequence_nll(&layout, &p, &mut ws, &window, 1);
        assert_eq!(n, m);
        assert!((a - b).abs() < 1e-4 * a.abs());
        let first = generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10);
        assert_eq!(first, generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10));
    }
}
