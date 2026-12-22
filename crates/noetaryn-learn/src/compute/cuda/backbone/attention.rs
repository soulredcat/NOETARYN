// SPDX-License-Identifier: Apache-2.0
//! Gated grouped-query attention on the device, with QK-Norm, RoPE within
//! the window or NoPE over the causal context, and the per-element output
//! gate, and its adjoint (crate::backbone's attention.rs).

use crate::backbone::BlockPlan;

use super::super::{int, long, GpuError, A};
use super::stack::Ctx;
use super::tape::{AttnTape, Scratch};

fn window(c: &Ctx<'_>, plan: &BlockPlan) -> A {
    A::I(if plan.rope { c.layout.config.attention.window as i32 } else { -1 })
}

fn scale(c: &Ctx<'_>) -> f32 {
    1.0 / (c.x.dim as f32).sqrt()
}

/// Rotates `x` (`rows × heads × dim`) by `sign` times the RoPE angles.
fn rope(c: &Ctx<'_>, x: u64, heads: usize, sign: f32) -> Result<(), GpuError> {
    let n = c.x.rows * heads * c.x.dim / 2;
    c.dev.each("rope", n, &[A::P(x), A::P(c.meta.rope.ptr), A::P(c.meta.pos.ptr), long(n), int(heads), int(c.x.dim), A::F(sign)])
}

/// Shape arguments shared by the attention kernels.
fn shape(c: &Ctx<'_>) -> [A; 5] {
    let x = c.x;
    [int(x.seqs), int(x.t), int(x.heads), int(x.kvh), int(x.dim)]
}

/// `off`: `w_q`, `w_k`, `w_v`, `w_gate`, `w_o`, `q_norm.g`, `k_norm.g`.
/// Writes `out` (`rows × d`).
pub(super) fn forward(c: &Ctx<'_>, plan: &BlockPlan, hn: u64, t: &AttnTape, out: u64) -> Result<(), GpuError> {
    let (dev, x, off) = (c.dev, c.x, &plan.mixer_tensors);
    let (rows, d, hq, hkv) = (x.rows, x.d, x.hq(), x.hkv());
    for (i, width) in [hq, hkv, hkv, hq].into_iter().enumerate() {
        dev.mm((rows, d, width), hn, c.at(off[i]), t.proj[i].ptr, false)?;
    }
    for (src, n, heads, gain) in [(&t.proj[0], &t.qn, x.heads, off[5]), (&t.proj[1], &t.kn, x.kvh, off[6])] {
        dev.warp_rows("norm_forward", rows * heads, &[A::P(src.ptr), A::P(c.at(gain)), int(x.dim), A::I(1), A::P(n.y.ptr), A::P(n.inv.ptr)])?;
    }
    dev.copy(t.qr.ptr, t.qn.y.ptr, rows * hq)?;
    dev.copy(t.kr.ptr, t.kn.y.ptr, rows * hkv)?;
    if plan.rope {
        rope(c, t.qr.ptr, x.heads, 1.0)?;
        rope(c, t.kr.ptr, x.kvh, 1.0)?;
    }
    let m = &c.meta;
    let [seqs, tt, heads, kvh, dim] = shape(c);
    let args = [A::P(t.qr.ptr), A::P(t.kr.ptr), A::P(m.pos.ptr), A::P(m.hole0.ptr), A::P(m.hole1.ptr), seqs, tt, heads, kvh, dim, window(c, plan), A::F(scale(c)), A::P(t.probs.ptr)];
    dev.each("scores", x.probs(), &args)?;
    let prob_rows = x.seqs * x.heads * x.t;
    dev.each("softmax_rows", prob_rows, &[A::P(t.probs.ptr), long(prob_rows), int(x.t)])?;
    dev.each("attend_values", rows * hq, &[A::P(t.probs.ptr), A::P(t.proj[2].ptr), seqs, tt, heads, kvh, dim, A::P(t.y.ptr)])?;
    dev.each("gate_forward", rows * hq, &[A::P(t.y.ptr), A::P(t.proj[3].ptr), long(rows * hq), A::I(0), A::P(t.gated.ptr)])?;
    dev.mm((rows, hq, d), t.gated.ptr, c.at(off[4]), out, false)
}

/// Adds the parameter gradients and overwrites `dx` with the input gradient.
pub(super) fn backward(c: &Ctx<'_>, plan: &BlockPlan, hn: u64, t: &AttnTape, dout: u64, dx: u64, s: &Scratch) -> Result<(), GpuError> {
    let (dev, x, off) = (c.dev, c.x, &plan.mixer_tensors);
    let (rows, d, hq, hkv) = (x.rows, x.d, x.hq(), x.hkv());
    let w = |i: usize| s.w[i].ptr;
    let (dgated, dy, dgate, dqr, dkr, dv, dq, dk) = (w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7));
    dev.mm_dx((rows, hq, d), dout, c.at(off[4]), dgated, false)?;
    dev.mm_dw((rows, hq, d), t.gated.ptr, dout, c.grad(off[4]))?;
    dev.each("gate_backward", rows * hq, &[A::P(dgated), A::P(t.y.ptr), A::P(t.proj[3].ptr), long(rows * hq), A::I(0), A::P(dy), A::P(dgate)])?;
    let [seqs, tt, heads, kvh, dim] = shape(c);
    let dp = s.dprobs.ptr;
    dev.each("attend_dprob", x.probs(), &[A::P(dy), A::P(t.proj[2].ptr), A::P(t.probs.ptr), seqs, tt, heads, kvh, dim, A::P(dp)])?;
    let prob_rows = x.seqs * x.heads * x.t;
    dev.each("softmax_backward_rows", prob_rows, &[A::P(t.probs.ptr), A::P(dp), long(prob_rows), int(x.t), A::F(scale(c))])?;
    dev.each("attend_dq", rows * hq, &[A::P(dp), A::P(t.kr.ptr), seqs, tt, heads, kvh, dim, A::P(dqr)])?;
    dev.each("attend_dkv", rows * hkv, &[A::P(dp), A::P(t.probs.ptr), A::P(t.qr.ptr), A::P(dy), seqs, tt, heads, kvh, dim, A::P(dkr), A::P(dv)])?;
    if plan.rope {
        rope(c, dqr, x.heads, -1.0)?;
        rope(c, dkr, x.kvh, -1.0)?;
    }
    for (dr, src, n, out, heads, gain) in [(dqr, &t.proj[0], &t.qn, dq, x.heads, off[5]), (dkr, &t.proj[1], &t.kn, dk, x.kvh, off[6])] {
        let args = [A::P(dr), A::P(src.ptr), A::P(n.inv.ptr), A::P(c.at(gain)), int(x.dim), A::I(1), A::I(0), A::P(out), A::P(s.contrib.ptr)];
        dev.warp_rows("norm_backward", rows * heads, &args)?;
        dev.colsum(rows * heads, x.dim, s.contrib.ptr, c.grad(gain), None)?;
    }
    for (i, (g, width)) in [(dq, hq), (dk, hkv), (dv, hkv), (dgate, hq)].into_iter().enumerate() {
        dev.mm_dx((rows, d, width), g, c.at(off[i]), dx, i > 0)?;
        dev.mm_dw((rows, d, width), hn, g, c.grad(off[i]))?;
    }
    Ok(())
}
