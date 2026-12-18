// SPDX-License-Identifier: Apache-2.0
//! A step's inputs and the forward pass through the blocks.

use super::*;

impl MixedEngine {
    /// Writes the inputs and targets of `windows` (`batch` windows of
    /// `ctx + 1` tokens) and, per micro-batch, the token → positions index of
    /// the embedding gradient (a counting sort) into the host batch.
    pub(super) fn stage(&mut self, windows: &[u32]) -> Result<(), GpuError> {
        let c = self.layout.config;
        let (t, vocab, n) = (c.ctx, c.vocab, self.rows());
        if windows.len() != self.batch * (t + 1) {
            return Err(GpuError(format!("expected {} window tokens, got {}", self.batch * (t + 1), windows.len())));
        }
        if let Some(bad) = windows.iter().find(|&&id| id as usize >= vocab) {
            return Err(GpuError(format!("token {bad} outside the vocabulary")));
        }
        let h = &mut self.host;
        let (ids, targets) = (h.ids.slice_mut(), h.targets.slice_mut());
        for ((w, ids), targets) in windows.chunks(t + 1).zip(ids.chunks_mut(t)).zip(targets.chunks_mut(t)) {
            ids.copy_from_slice(&w[..t]);
            targets.copy_from_slice(&w[1..]);
        }
        let mut fill = vec![0u32; vocab];
        for ((ids, start), order) in ids.chunks(n).zip(h.start.slice_mut().chunks_mut(vocab + 1)).zip(h.order.slice_mut().chunks_mut(n)) {
            start.fill(0);
            for &id in ids {
                start[id as usize + 1] += 1;
            }
            for i in 0..vocab {
                start[i + 1] += start[i];
            }
            fill.copy_from_slice(&start[..vocab]);
            for (pos, &id) in ids.iter().enumerate() {
                order[fill[id as usize] as usize] = pos as u32;
                fill[id as usize] += 1;
            }
        }
        Ok(())
    }

    /// Queues the copies of the staged batch and step scalars to the device.
    pub(super) fn enqueue_inputs(&self) -> Result<(), GpuError> {
        let (a, h) = (&self.a, &self.host);
        self.copy_in(&a.ids, &h.ids)?;
        self.copy_in(&a.targets, &h.targets)?;
        self.copy_in(&a.tok_start, &h.start)?;
        self.copy_in(&a.tok_order, &h.order)?;
        self.copy_in(&a.scalars, &h.scalars)
    }

    /// Queues the copies of the per-position losses and the gradient norm
    /// to the host batch.
    pub(super) fn enqueue_outputs(&mut self) -> Result<(), GpuError> {
        let (a, h) = (&self.a, &mut self.host);
        Self::copy_out(&self.stream, &mut h.losses, &a.losses)?;
        Self::copy_out(&self.stream, &mut h.norm, &a.norm)
    }

    /// `y = LayerNorm(x)` in BF16 with gain at parameter offset `gain` (bias
    /// directly after it); keeps the row statistics.
    fn layernorm(&self, y: u64, mean: u64, rstd: u64, x: u64, gain: usize) -> Result<(), GpuError> {
        let (n, d) = (self.rows(), self.layout.config.d_model);
        let (g, b) = (self.w.p.at(gain), self.w.p.at(gain + d));
        self.launch("ln_fwd", Self::warps(n), &[A::P(y), A::P(mean), A::P(rstd), A::P(x), A::P(g), A::P(b), int(d), int(n)])
    }

    /// Embedding, every block and the final LayerNorm of micro-batch `i`;
    /// saves what the backward pass needs.
    pub(super) fn forward(&self, i: usize) -> Result<(), GpuError> {
        let (lay, a, w) = (&self.layout, &self.a, &self.w);
        let c = lay.config;
        let (n, d, ff) = (self.rows(), c.d_model, c.d_ff);
        let (nd, nff, heads) = (n * d, n * ff, self.micro * c.n_head * c.ctx);
        let ids = a.ids.ptr + 4 * (i * n) as u64;
        self.launch("embed", per_row(n), &[A::P(a.x.at(0)), A::P(w.p.at(lay.tok())), A::P(w.p.at(lay.pos())), A::P(ids), int(c.ctx), int(d)])?;
        for (l, o) in lay.layers().iter().enumerate() {
            let (x, xmid, xout) = (a.x.at(l * nd), a.xmid.at(l * nd), a.x.at((l + 1) * nd));
            let (ln1, ln2, qkv, y) = (a.ln1.at(l * nd), a.ln2.at(l * nd), a.qkv.at(3 * l * nd), a.y.at(l * nd));
            self.layernorm(ln1, a.mean1.at(l * n), a.rstd1.at(l * n), x, o.ln1_g)?;
            let g = Gemm { out: Elem::Bf16, epilogue: Epilogue::Bias, ..Gemm::new(n, 3 * d, d, false, false) };
            self.mm(g, Operands { a: ln1, b: self.w16(o.w_qkv), d: qkv, bias: self.w16(o.b_qkv), ..Default::default() })?;
            let t = Tensors { qkv, y, lse: a.lse.at(l * heads), ..Default::default() };
            // SAFETY: qkv, y and lse are this layer's saved buffers, sized for the step.
            unsafe { self.attention.forward(self.attention_shape(), &t) }?;
            // Residual adds in FP32: xmid = x + y·W_o + b_o, x' = xmid + gelu(..)·W_proj + b_proj.
            let g = Gemm { accumulate: true, epilogue: Epilogue::Bias, ..Gemm::new(n, d, d, false, false) };
            self.mm(g, Operands { a: y, b: self.w16(o.w_o), c: x, d: xmid, bias: w.p.at(o.b_o), ..Default::default() })?;
            self.layernorm(ln2, a.mean2.at(l * n), a.rstd2.at(l * n), xmid, o.ln2_g)?;
            let g = Gemm { out: Elem::Bf16, epilogue: Epilogue::GeluAuxBias, ..Gemm::new(n, ff, d, false, false) };
            self.mm(g, Operands { a: ln2, b: self.w16(o.w_fc), d: a.fcact.at(l * nff), bias: self.w16(o.b_fc), aux: a.fcpre.at(l * nff), ..Default::default() })?;
            let g = Gemm { accumulate: true, epilogue: Epilogue::Bias, ..Gemm::new(n, d, ff, false, false) };
            self.mm(g, Operands { a: a.fcact.at(l * nff), b: self.w16(o.w_proj), c: xmid, d: xout, bias: w.p.at(o.b_proj), ..Default::default() })?;
        }
        self.layernorm(a.lnf.at(0), a.meanf.at(0), a.rstdf.at(0), a.x.at(c.n_layer * nd), lay.lnf_g())
    }
}
