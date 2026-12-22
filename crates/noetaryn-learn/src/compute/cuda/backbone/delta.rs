// SPDX-License-Identifier: Apache-2.0
//! The Gated DeltaNet-2 mixer on the device and its adjoint
//! (crate::backbone's delta.rs): input projections, causal convolutions,
//! activations and per-head L2 normalization, gates and decay, the state
//! recurrence, the per-head output RMSNorm, the SiLU output gate and the
//! output projection.

use super::super::{int, long, GpuError, A};
use super::stack::Ctx;
use super::tape::{DeltaTape, Scratch};

/// Widths of the seven input projections (delta.rs order).
fn widths(c: &Ctx<'_>) -> [usize; 7] {
    let (k, v) = (c.x.hk(), c.x.hv());
    [k, k, v, k, v, k, v]
}

/// The recurrence's shape arguments: sequences, T, heads, K, V.
fn shape(c: &Ctx<'_>) -> [A; 5] {
    [int(c.x.seqs), int(c.x.t), int(c.x.gh), int(c.x.gk), int(c.x.gv)]
}

/// `off`: `w_q`, `w_k`, `w_v`, `w_erase`, `w_write`, `w_decay`, `w_gate`,
/// `w_o`, `conv_q`, `conv_k`, `conv_v`, `a_log`, `decay_bias`,
/// `out_norm.g`. Writes `out` (`rows × d`).
pub(super) fn forward(c: &Ctx<'_>, off: &[usize], hn: u64, t: &DeltaTape, out: u64) -> Result<(), GpuError> {
    let (dev, x) = (c.dev, c.x);
    let (rows, d, hk, hv) = (x.rows, x.d, x.hk(), x.hv());
    let w = widths(c);
    for (i, &width) in w.iter().enumerate() {
        dev.mm((rows, d, width), hn, c.at(off[i]), t.pre[i].ptr, false)?;
    }
    let pred = c.meta.pred.ptr;
    for i in 0..3 {
        dev.each("conv_forward", rows * w[i], &[A::P(t.pre[i].ptr), A::P(c.at(off[8 + i])), A::P(pred), int(rows), int(w[i]), int(x.taps), A::P(t.conv[i].ptr)])?;
    }
    for (src, n, kind, dst) in [(&t.conv[0], rows * hk, 1, &t.qa), (&t.conv[1], rows * hk, 1, &t.ka), (&t.conv[2], rows * hv, 1, &t.v), (&t.pre[3], rows * hk, 0, &t.erase), (&t.pre[4], rows * hv, 0, &t.write)] {
        dev.each("act_forward", n, &[A::P(src.ptr), long(n), A::I(kind), A::P(dst.ptr)])?;
    }
    for (src, n) in [(&t.qa, &t.qn), (&t.ka, &t.kn)] {
        dev.rows("norm_forward", rows * x.gh, &[A::P(src.ptr), A::P(0), int(x.gk), A::I(0), A::P(n.y.ptr), A::P(n.inv.ptr)])?;
    }
    let args = [A::P(t.pre[5].ptr), A::P(c.at(off[12])), A::P(c.at(off[11])), long(rows * hk), int(hk), int(x.gk), A::P(t.u.ptr), A::P(t.decay.ptr), A::P(t.alpha.ptr)];
    dev.each("decay_forward", rows * hk, &args)?;
    let [seqs, tt, heads, kd, vd] = shape(c);
    let inputs = [A::P(t.qn.y.ptr), A::P(t.kn.y.ptr), A::P(t.v.ptr), A::P(t.erase.ptr), A::P(t.write.ptr), A::P(t.alpha.ptr), A::P(pred)];
    let rest = [seqs, tt, heads, kd, vd, A::P(t.states.ptr), A::P(t.o.ptr), A::P(t.r.ptr)];
    dev.each("recur_forward", x.seqs * hv, &[&inputs[..], &rest[..]].concat())?;
    dev.rows("norm_forward", rows * x.gh, &[A::P(t.o.ptr), A::P(c.at(off[13])), int(x.gv), A::I(1), A::P(t.on.y.ptr), A::P(t.on.inv.ptr)])?;
    dev.each("gate_forward", rows * hv, &[A::P(t.on.y.ptr), A::P(t.pre[6].ptr), long(rows * hv), A::I(1), A::P(t.gated.ptr)])?;
    dev.mm((rows, hv, d), t.gated.ptr, c.at(off[7]), out, false)
}

/// Adds the parameter gradients and overwrites `dx` with the input gradient.
pub(super) fn backward(c: &Ctx<'_>, off: &[usize], hn: u64, t: &DeltaTape, dout: u64, dx: u64, s: &Scratch) -> Result<(), GpuError> {
    let (dev, x) = (c.dev, c.x);
    let (rows, d, hk, hv) = (x.rows, x.d, x.hk(), x.hv());
    let w = |i: usize| s.w[i].ptr;
    let pred = c.meta.pred.ptr;
    dev.mm_dx((rows, hv, d), dout, c.at(off[7]), w(0), false)?;
    dev.mm_dw((rows, hv, d), t.gated.ptr, dout, c.grad(off[7]))?;
    dev.each("gate_backward", rows * hv, &[A::P(w(0)), A::P(t.on.y.ptr), A::P(t.pre[6].ptr), long(rows * hv), A::I(1), A::P(w(1)), A::P(w(2))])?;
    let args = [A::P(w(1)), A::P(t.o.ptr), A::P(t.on.inv.ptr), A::P(c.at(off[13])), int(x.gv), A::I(1), A::I(0), A::P(w(3)), A::P(s.contrib.ptr)];
    dev.rows("norm_backward", rows * x.gh, &args)?;
    dev.colsum(rows * x.gh, x.gv, s.contrib.ptr, c.grad(off[13]), None)?;
    // The recurrence: state gradients in `acc`, then the sums over values.
    dev.zero(s.acc.ptr, x.states())?;
    let [seqs, tt, heads, kd, vd] = shape(c);
    let inputs = [A::P(t.qn.y.ptr), A::P(t.kn.y.ptr), A::P(t.v.ptr), A::P(t.erase.ptr), A::P(t.write.ptr), A::P(t.alpha.ptr), A::P(pred)];
    let rest = [seqs, tt, heads, kd, vd, A::P(s.acc.ptr), A::P(w(4)), A::P(w(5)), A::P(w(6))];
    dev.each("recur_backward", x.seqs * hv, &[&[A::P(w(3))][..], &inputs[..], &rest[..]].concat())?;
    let args = [A::P(w(3)), A::P(t.kn.y.ptr), A::P(t.v.ptr), A::P(t.erase.ptr), A::P(t.write.ptr), A::P(t.alpha.ptr), A::P(pred), A::P(t.states.ptr), A::P(s.acc.ptr), A::P(w(4)), A::P(t.r.ptr)];
    let rest = [int(rows), heads, kd, vd, A::P(w(7)), A::P(w(8)), A::P(w(9)), A::P(w(10))];
    dev.each("recur_reduce", rows * hk, &[&args[..], &rest[..]].concat())?;
    // Decay: the bias gradient per channel, `a_log` per head.
    let args = [A::P(w(10)), A::P(t.alpha.ptr), A::P(t.decay.ptr), A::P(t.u.ptr), A::P(c.at(off[11])), long(rows * hk), int(hk), int(x.gk), A::P(w(11)), A::P(s.contrib.ptr)];
    dev.each("decay_backward", rows * hk, &args)?;
    dev.colsum(rows, hk, w(11), c.grad(off[12]), None)?;
    dev.zero(w(14), hk)?;
    dev.colsum(rows, hk, s.contrib.ptr, w(14), None)?;
    dev.each("group_sum", x.gh, &[A::P(w(14)), int(x.gh), int(x.gk), A::P(c.grad(off[11]))])?;
    dev.each("act_backward", rows * hk, &[A::P(w(9)), A::P(t.erase.ptr), long(rows * hk), A::I(0), A::P(w(12))])?;
    dev.each("act_backward", rows * hv, &[A::P(w(5)), A::P(t.write.ptr), long(rows * hv), A::I(0), A::P(w(13))])?;
    // q and k: L2 normalization, then SiLU; v: SiLU. Then the convolutions.
    for (dn, src, n, conv, dconv) in [(w(7), &t.qa, &t.qn, &t.conv[0], w(7)), (w(8), &t.ka, &t.kn, &t.conv[1], w(8))] {
        dev.rows("norm_backward", rows * x.gh, &[A::P(dn), A::P(src.ptr), A::P(n.inv.ptr), A::P(0), int(x.gk), A::I(0), A::I(0), A::P(w(15)), A::P(0)])?;
        dev.each("act_backward", rows * hk, &[A::P(w(15)), A::P(conv.ptr), long(rows * hk), A::I(1), A::P(dconv)])?;
    }
    dev.each("act_backward", rows * hv, &[A::P(w(6)), A::P(t.conv[2].ptr), long(rows * hv), A::I(1), A::P(w(15))])?;
    let widths = widths(c);
    let dpre = [w(9), w(10), w(4), w(12), w(13), w(11), w(2)];
    for (i, dconv) in [w(7), w(8), w(15)].into_iter().enumerate() {
        let ch = widths[i];
        let args = [A::P(dconv), A::P(t.pre[i].ptr), A::P(c.at(off[8 + i])), A::P(pred), seqs, tt, int(ch), int(x.taps), A::P(dpre[i]), A::P(s.contrib.ptr)];
        dev.each("conv_backward", x.seqs * ch, &args)?;
        dev.colsum(x.seqs, ch * x.taps, s.contrib.ptr, c.grad(off[8 + i]), None)?;
    }
    for (i, &width) in widths.iter().enumerate() {
        dev.mm_dx((rows, d, width), dpre[i], c.at(off[i]), dx, i > 0)?;
        dev.mm_dw((rows, d, width), hn, dpre[i], c.grad(off[i]))?;
    }
    Ok(())
}
