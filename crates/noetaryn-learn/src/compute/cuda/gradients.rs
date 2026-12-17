// SPDX-License-Identifier: Apache-2.0
//! Forward and backward pass over one batch on the device.

use super::*;

impl GpuEngine {
    /// Forward and backward over `windows` (`batch` windows of `ctx + 1`
    /// tokens). Leaves the gradient of `loss_scale · Σ NLL` in the device
    /// gradient buffer; returns the summed NLL in nats.
    pub fn gradients(&mut self, windows: &[u32], loss_scale: f32) -> Result<f64, GpuError> {
        let c = self.layout.config;
        let (bsz, t, d, h, ff, vocab) = (self.batch, c.ctx, c.d_model, c.n_head, c.d_ff, c.vocab);
        let hd = d / h;
        let n = bsz * t;
        if windows.len() != bsz * (t + 1) {
            return Err(GpuError(format!("expected {} window tokens, got {}", bsz * (t + 1), windows.len())));
        }
        // Inputs, targets and the token -> positions index (counting sort).
        let mut ids = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        for w in windows.chunks(t + 1) {
            ids.extend_from_slice(&w[..t]);
            targets.extend_from_slice(&w[1..]);
        }
        if let Some(bad) = windows.iter().find(|&&id| id as usize >= vocab) {
            return Err(GpuError(format!("token {bad} outside the vocabulary")));
        }
        let mut start = vec![0u32; vocab + 1];
        for &id in &ids {
            start[id as usize + 1] += 1;
        }
        for i in 0..vocab {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut order = vec![0u32; n];
        for (pos, &id) in ids.iter().enumerate() {
            order[fill[id as usize] as usize] = pos as u32;
            fill[id as usize] += 1;
        }
        let a = &self.a;
        self.upload_u32(&a.ids, &ids)?;
        self.upload_u32(&a.targets, &targets)?;
        self.upload_u32(&a.tok_start, &start)?;
        self.upload_u32(&a.tok_order, &order)?;

        let lay = &self.layout;
        let (nd, nff) = (n * d, n * ff);
        let bh = bsz * h;
        let (att_sz, head_sz) = (t * t, t * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let p = |off: usize| self.p.at(off);
        let g = |off: usize| self.g.at(off);
        let (tok, pos, lnf_g) = (lay.tok(), lay.pos(), lay.lnf_g());
        let split = |dst: u64, src: u64, stride: usize, off: usize| {
            self.launch("split_cols", grid(nd), &[A::P(dst), A::P(src), int(stride), int(off), int(t), int(h), int(hd), long(nd)])
        };
        let merge = |dst: u64, src: u64, stride: usize, off: usize| {
            self.launch("merge_cols", grid(nd), &[A::P(dst), A::P(src), int(stride), int(off), int(t), int(h), int(hd), long(nd)])
        };
        let bias = |y: u64, x: u64, b: usize, count: usize, width: usize, with_x: bool| {
            self.launch("bias_rows", grid(count), &[A::P(y), A::P(x), A::P(p(b)), long(count), int(width), A::I(i32::from(with_x))])
        };
        let layernorm = |y: u64, mean: u64, rstd: u64, x: u64, gain: usize| {
            self.launch("layernorm_fwd", per_row(n), &[A::P(y), A::P(mean), A::P(rstd), A::P(x), A::P(p(gain)), A::P(p(gain + d)), int(d)])
        };

        self.zero(self.g.at(0), lay.total)?;
        self.launch("embed", per_row(n), &[A::P(a.x.at(0)), A::P(p(tok)), A::P(p(pos)), A::P(a.ids.ptr), int(t), int(d)])?;
        for (li, o) in lay.layers().iter().enumerate() {
            let x = a.x.at(li * nd);
            let ln1 = a.ln1.at(li * nd);
            layernorm(ln1, a.mean1.at(li * n), a.rstd1.at(li * n), x, o.ln1_g)?;
            let qkv = a.qkv.at(0);
            bias(qkv, qkv, o.b_qkv, 3 * nd, 3 * d, false)?;
            self.gemm(false, false, (n, 3 * d, d), (ln1, d, 0), (p(o.w_qkv), 3 * d, 0), (qkv, 3 * d, 0), 1, 1.0, 1.0)?;
            let (q, k, v) = (a.q.at(li * nd), a.k.at(li * nd), a.v.at(li * nd));
            split(q, qkv, 3 * d, 0)?;
            split(k, qkv, 3 * d, d)?;
            split(v, qkv, 3 * d, 2 * d)?;
            let att = a.att.at(li * bh * att_sz);
            self.gemm(false, true, (t, t, hd), (q, hd, head_sz), (k, hd, head_sz), (att, t, att_sz), bh, scale, 0.0)?;
            self.launch("causal_softmax", per_row(bh * t), &[A::P(att), int(t)])?;
            let yh = a.yh.at(0);
            self.gemm(false, false, (t, hd, t), (att, t, att_sz), (v, hd, head_sz), (yh, hd, head_sz), bh, 1.0, 0.0)?;
            let y = a.y.at(li * nd);
            merge(y, yh, d, 0)?;
            let xmid = a.xmid.at(li * nd);
            bias(xmid, x, o.b_o, nd, d, true)?;
            self.gemm(false, false, (n, d, d), (y, d, 0), (p(o.w_o), d, 0), (xmid, d, 0), 1, 1.0, 1.0)?;
            let ln2 = a.ln2.at(li * nd);
            layernorm(ln2, a.mean2.at(li * n), a.rstd2.at(li * n), xmid, o.ln2_g)?;
            let fcpre = a.fcpre.at(li * nff);
            bias(fcpre, fcpre, o.b_fc, nff, ff, false)?;
            self.gemm(false, false, (n, ff, d), (ln2, d, 0), (p(o.w_fc), ff, 0), (fcpre, ff, 0), 1, 1.0, 1.0)?;
            let fcact = a.fcact.at(li * nff);
            self.launch("gelu_fwd", grid(nff), &[A::P(fcact), A::P(fcpre), long(nff)])?;
            let xout = a.x.at((li + 1) * nd);
            bias(xout, xmid, o.b_proj, nd, d, true)?;
            self.gemm(false, false, (n, d, ff), (fcact, ff, 0), (p(o.w_proj), d, 0), (xout, d, 0), 1, 1.0, 1.0)?;
        }
        let xl = a.x.at(c.n_layer * nd);
        let (lnf, meanf, rstdf) = (a.lnf.at(0), a.meanf.at(0), a.rstdf.at(0));
        layernorm(lnf, meanf, rstdf, xl, lnf_g)?;
        let logits = a.logits.at(0);
        self.gemm(false, true, (n, vocab, d), (lnf, d, 0), (p(tok), d, 0), (logits, vocab, 0), 1, 1.0, 0.0)?;
        self.launch("xent", per_row(n), &[A::P(logits), A::P(a.losses.at(0)), A::P(a.targets.ptr), int(vocab), A::F(loss_scale)])?;

        // Backward. `logits` now holds d(logits).
        let (dx, dxmid, dln) = (a.dx.at(0), a.dxmid.at(0), a.dln.at(0));
        self.gemm(false, false, (n, d, vocab), (logits, vocab, 0), (p(tok), d, 0), (dln, d, 0), 1, 1.0, 0.0)?;
        self.gemm(true, false, (vocab, d, n), (logits, vocab, 0), (lnf, d, 0), (g(tok), d, 0), 1, 1.0, 1.0)?;
        self.zero(dx, nd)?;
        self.layernorm_backward(dx, dln, xl, lnf_g, meanf, rstdf, n)?;
        for (li, o) in lay.layers().iter().enumerate().rev() {
            // dx = ∂L/∂(block output); through the residual it also reaches xmid.
            let (x, xmid) = (a.x.at(li * nd), a.xmid.at(li * nd));
            let (ln1, ln2) = (a.ln1.at(li * nd), a.ln2.at(li * nd));
            let (fcpre, fcact) = (a.fcpre.at(li * nff), a.fcact.at(li * nff));
            self.copy(dxmid, dx, nd)?;
            self.colsum_into(g(o.b_proj), dx, n, d)?;
            self.gemm(true, false, (ff, d, n), (fcact, ff, 0), (dx, d, 0), (g(o.w_proj), d, 0), 1, 1.0, 1.0)?;
            let dfc = a.dfc.at(0);
            self.gemm(false, true, (n, ff, d), (dx, d, 0), (p(o.w_proj), d, 0), (dfc, ff, 0), 1, 1.0, 0.0)?;
            self.launch("gelu_bwd", grid(nff), &[A::P(dfc), A::P(fcpre), long(nff)])?;
            self.colsum_into(g(o.b_fc), dfc, n, ff)?;
            self.gemm(true, false, (d, ff, n), (ln2, d, 0), (dfc, ff, 0), (g(o.w_fc), ff, 0), 1, 1.0, 1.0)?;
            self.gemm(false, true, (n, d, ff), (dfc, ff, 0), (p(o.w_fc), ff, 0), (dln, d, 0), 1, 1.0, 0.0)?;
            self.layernorm_backward(dxmid, dln, xmid, o.ln2_g, a.mean2.at(li * n), a.rstd2.at(li * n), n)?;

            // Attention sub-block; dx becomes ∂L/∂(block input).
            self.copy(dx, dxmid, nd)?;
            self.colsum_into(g(o.b_o), dxmid, n, d)?;
            let y = a.y.at(li * nd);
            self.gemm(true, false, (d, d, n), (y, d, 0), (dxmid, d, 0), (g(o.w_o), d, 0), 1, 1.0, 1.0)?;
            let dy = a.dy.at(0);
            self.gemm(false, true, (n, d, d), (dxmid, d, 0), (p(o.w_o), d, 0), (dy, d, 0), 1, 1.0, 0.0)?;
            let dyh = a.dyh.at(0);
            split(dyh, dy, d, 0)?;
            let (q, k, v) = (a.q.at(li * nd), a.k.at(li * nd), a.v.at(li * nd));
            let att = a.att.at(li * bh * att_sz);
            let datt = a.datt.at(0);
            let (dqh, dkh, dvh) = (a.dqh.at(0), a.dkh.at(0), a.dvh.at(0));
            self.gemm(false, true, (t, t, hd), (dyh, hd, head_sz), (v, hd, head_sz), (datt, t, att_sz), bh, 1.0, 0.0)?;
            self.gemm(true, false, (t, hd, t), (att, t, att_sz), (dyh, hd, head_sz), (dvh, hd, head_sz), bh, 1.0, 0.0)?;
            self.launch("softmax_bwd", per_row(bh * t), &[A::P(datt), A::P(att), int(t), A::F(scale)])?;
            self.gemm(false, false, (t, hd, t), (datt, t, att_sz), (k, hd, head_sz), (dqh, hd, head_sz), bh, 1.0, 0.0)?;
            self.gemm(true, false, (t, hd, t), (datt, t, att_sz), (q, hd, head_sz), (dkh, hd, head_sz), bh, 1.0, 0.0)?;
            let dqkv = a.dqkv.at(0);
            merge(dqkv, dqh, 3 * d, 0)?;
            merge(dqkv, dkh, 3 * d, d)?;
            merge(dqkv, dvh, 3 * d, 2 * d)?;
            self.colsum_into(g(o.b_qkv), dqkv, n, 3 * d)?;
            self.gemm(true, false, (d, 3 * d, n), (ln1, d, 0), (dqkv, 3 * d, 0), (g(o.w_qkv), 3 * d, 0), 1, 1.0, 1.0)?;
            self.gemm(false, true, (n, d, 3 * d), (dqkv, 3 * d, 0), (p(o.w_qkv), 3 * d, 0), (dln, d, 0), 1, 1.0, 0.0)?;
            self.layernorm_backward(dx, dln, x, o.ln1_g, a.mean1.at(li * n), a.rstd1.at(li * n), n)?;
        }
        self.launch("embed_bwd_tok", per_row(vocab), &[A::P(g(tok)), A::P(dx), A::P(a.tok_start.ptr), A::P(a.tok_order.ptr), int(d)])?;
        self.launch("embed_bwd_pos", per_row(t), &[A::P(g(pos)), A::P(dx), int(bsz), int(t), int(d)])?;

        let mut losses = vec![0f32; n];
        self.download(a.losses.at(0), &mut losses)?;
        Ok(losses.iter().map(|&x| f64::from(x)).sum())
    }
}
