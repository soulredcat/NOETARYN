// SPDX-License-Identifier: Apache-2.0
//! The output head: tied-embedding logits, cross-entropy and their
//! gradients, a chunk of rows at a time so the logits never exceed a fixed
//! budget whatever the vocabulary and batch.

use super::*;

impl MixedEngine {
    /// For micro-batch `i`: per-position NLL into `losses`, `∂L/∂lnf` (for
    /// `loss_scale · Σ NLL`) into `dln`, and the head's share of the
    /// token-embedding gradient added to the gradient buffer. Chunks run in
    /// row order.
    pub(super) fn head(&self, i: usize, loss_scale: f32) -> Result<(), GpuError> {
        let (lay, a) = (&self.layout, &self.a);
        let c = lay.config;
        let (n, d, v, vp) = (self.rows(), c.d_model, c.vocab, self.vp);
        let tok16 = self.w16(lay.tok());
        for r0 in (0..n).step_by(self.chunk) {
            let r = self.chunk.min(n - r0);
            let lnf = a.lnf.at(r0 * d);
            self.mm(Gemm::new(r, vp, d, false, true), Operands { a: lnf, b: tok16, d: a.logits.ptr, ..Default::default() })?;
            let targets = a.targets.ptr + 4 * (i * n + r0) as u64;
            self.launch("xent", per_row(r), &[A::P(a.dlogits.ptr), A::P(a.losses.at(i * n + r0)), A::P(a.logits.ptr), A::P(targets), int(v), int(vp), A::F(loss_scale)])?;
            self.mm(Gemm::new(r, d, vp, false, false), Operands { a: a.dlogits.ptr, b: tok16, d: a.dln.at(r0 * d), ..Default::default() })?;
            // Token-embedding rows only: the padding columns of dlogits are skipped by the stride.
            let g = Gemm { lda: vp, accumulate: true, ..Gemm::new(v, d, r, true, false) };
            self.mm(g, Operands { a: a.dlogits.ptr, b: lnf, d: self.w.g.at(lay.tok()), ..Default::default() })?;
        }
        Ok(())
    }
}
