// SPDX-License-Identifier: Apache-2.0
//! The backward pass through the blocks and the embeddings.

use super::*;

impl MixedEngine {
    /// `dx = dres + ∂/∂x` of the LayerNorm with gain at parameter offset
    /// `gain` (bias after it), in FP32 and BF16; adds its gain and bias
    /// gradients in fixed row order. `dres` may be 0 (no residual gradient).
    fn layernorm_backward(&self, (dx, dx16): (u64, u64), dres: u64, dy: u64, x: u64, gain: usize, (mean, rstd): (u64, u64)) -> Result<(), GpuError> {
        let (n, d) = (self.rows(), self.layout.config.d_model);
        let args = [A::P(dx), A::P(dx16), A::P(dres), A::P(dy), A::P(x), A::P(self.w.p.at(gain)), A::P(mean), A::P(rstd), int(d), int(n)];
        self.launch("ln_bwd", Self::warps(n), &args)?;
        let chunks = n.div_ceil(ROWS_PER_CHUNK);
        let (pg, pb) = (self.a.part.ptr, self.a.part2.ptr);
        self.launch("ln_param_partial", per_row(chunks), &[A::P(pg), A::P(pb), A::P(dy), A::P(x), A::P(mean), A::P(rstd), int(n), int(d), int(ROWS_PER_CHUNK)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.w.g.at(gain)), A::P(pg), int(chunks), int(d)])?;
        self.launch("sum_chunks", grid(d), &[A::P(self.w.g.at(gain + d)), A::P(pb), int(chunks), int(d)])
    }

    /// `∂/∂W` of the weight at offset `w` (`m × k`, input `x`, output
    /// gradient `dy`), added to the step's gradient, and the gradient of the
    /// bias at offset `b`: written directly when the batch is one
    /// micro-batch, else added from scratch (the fused bias gradient
    /// overwrites its destination).
    fn weight_gradient(&self, (m, k): (usize, usize), x: u64, dy: u64, (w, b): (usize, usize)) -> Result<(), GpuError> {
        let g = Gemm { accumulate: true, epilogue: Epilogue::BiasGradOfB, ..Gemm::new(m, k, self.rows(), true, false) };
        let split = self.batch > self.micro;
        let bias = if split { self.a.bgrad.ptr } else { self.w.g.at(b) };
        self.mm(g, Operands { a: x, b: dy, d: self.w.g.at(w), bias, ..Default::default() })?;
        if split {
            self.launch("add_into", grid(k), &[A::P(self.w.g.at(b)), A::P(self.a.bgrad.ptr), int(k)])?;
        }
        Ok(())
    }

    /// From `dln = ∂L/∂lnf` (left by the head for micro-batch `i`) to every
    /// parameter gradient, added to the step's.
    pub(super) fn backward(&self, i: usize) -> Result<(), GpuError> {
        let (lay, a) = (&self.layout, &self.a);
        let c = lay.config;
        let (n, d, ff) = (self.rows(), c.d_model, c.d_ff);
        let (nd, nff, heads) = (n * d, n * ff, self.micro * c.n_head * c.ctx);
        let g = |off: usize| self.w.g.at(off);
        let (dx, dxmid, dln) = (a.dx.at(0), a.dxmid.at(0), a.dln.at(0));
        self.layernorm_backward((dx, a.dx16.ptr), 0, dln, a.x.at(c.n_layer * nd), lay.lnf_g(), (a.meanf.ptr, a.rstdf.ptr))?;
        for (l, o) in lay.layers().iter().enumerate().rev() {
            // MLP: dx holds ∂L/∂(block output); the weight products also yield the bias gradients.
            self.weight_gradient((ff, d), a.fcact.at(l * nff), a.dx16.ptr, (o.w_proj, o.b_proj))?;
            let gd = Gemm { out: Elem::Bf16, epilogue: Epilogue::DGelu, ..Gemm::new(n, ff, d, false, true) };
            self.mm(gd, Operands { a: a.dx16.ptr, b: self.w16(o.w_proj), d: a.dfc.ptr, aux: a.fcpre.at(l * nff), ..Default::default() })?;
            self.weight_gradient((d, ff), a.ln2.at(l * nd), a.dfc.ptr, (o.w_fc, o.b_fc))?;
            self.mm(Gemm::new(n, d, ff, false, true), Operands { a: a.dfc.ptr, b: self.w16(o.w_fc), d: dln, ..Default::default() })?;
            self.layernorm_backward((dxmid, a.dxmid16.ptr), dx, dln, a.xmid.at(l * nd), o.ln2_g, (a.mean2.at(l * n), a.rstd2.at(l * n)))?;

            // Attention: dxmid holds ∂L/∂xmid; dx becomes ∂L/∂(block input).
            self.weight_gradient((d, d), a.y.at(l * nd), a.dxmid16.ptr, (o.w_o, o.b_o))?;
            let gy = Gemm { out: Elem::Bf16, ..Gemm::new(n, d, d, false, true) };
            self.mm(gy, Operands { a: a.dxmid16.ptr, b: self.w16(o.w_o), d: a.dy.ptr, ..Default::default() })?;
            let t = Tensors { qkv: a.qkv.at(3 * l * nd), holes: self.holes(i), y: a.y.at(l * nd), lse: a.lse.at(l * heads), dy: a.dy.ptr, delta: a.delta.ptr, dqkv: a.dqkv.ptr };
            // SAFETY: this layer's saved forward buffers and the step's scratch, sized for the step.
            unsafe { self.attention.backward(self.attention_shape(), &t) }?;
            self.weight_gradient((d, 3 * d), a.ln1.at(l * nd), a.dqkv.ptr, (o.w_qkv, o.b_qkv))?;
            self.mm(Gemm::new(n, d, 3 * d, false, true), Operands { a: a.dqkv.ptr, b: self.w16(o.w_qkv), d: dln, ..Default::default() })?;
            self.layernorm_backward((dx, a.dx16.ptr), dxmid, dln, a.x.at(l * nd), o.ln1_g, (a.mean1.at(l * n), a.rstd1.at(l * n)))?;
        }
        let (tok, pos) = (lay.tok(), lay.pos());
        let (start, order) = (a.tok_start.at(i * (c.vocab + 1)), a.tok_order.at(i * n));
        self.launch("embed_bwd", per_row(c.vocab), &[A::P(g(tok)), A::P(dx), A::P(start), A::P(order), int(d)])?;
        let (start, order) = (a.pos_start.at(i * (c.ctx + 1)), a.pos_order.at(i * n));
        self.launch("embed_bwd", per_row(c.ctx), &[A::P(g(pos)), A::P(dx), A::P(start), A::P(order), int(d)])
    }
}
