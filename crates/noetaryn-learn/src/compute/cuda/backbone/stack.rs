// SPDX-License-Identifier: Apache-2.0
//! One application of a stack (prelude, core or coda) on the device and its
//! adjoint (crate::backbone's stack.rs): each sublayer reads an Attention
//! Residuals mixture of the stack's sources, normalizes it with RMSNorm and
//! applies its mixer or its adaptive SwiGLU feed-forward network; the
//! output is a final mixture.

use crate::backbone::{BackboneLayout, Mixer};

use super::super::{int, long, Buf, GpuError, A};
use super::device::Dev;
use super::recur::RecurScratch;
use super::tape::{Dims, FfnTape, Mix, Scratch, StackTape};
use super::{attention, delta};

/// Per-row slot data of the batch: positions, the hidden span of each
/// token's window indices, the predecessor on its chain (−1: none), and the
/// RoPE table (positions × dim/2 × [cos, sin]).
pub(super) struct Meta {
    pub pos: Buf<i32>,
    pub hole0: Buf<i32>,
    pub hole1: Buf<i32>,
    pub pred: Buf<i32>,
    /// 1 for a token that a later token continues from across a trace.
    pub branch: Buf<i32>,
    /// Each row's successors along the chains (delta::successors): the
    /// offsets and the entries.
    pub succ_start: Buf<i32>,
    pub succ: Buf<i32>,
    pub rope: Buf<f32>,
}

/// Device, layout, batch shape, parameter and gradient addresses, slot
/// data and the recurrence's scratch shared by every stack application of
/// a pass.
pub(super) struct Ctx<'a> {
    pub dev: &'a Dev,
    pub layout: &'a BackboneLayout,
    pub x: Dims,
    pub params: u64,
    pub grads: u64,
    pub meta: &'a Meta,
    pub recur: &'a RecurScratch,
}

impl Ctx<'_> {
    /// Address of the parameter at `offset`.
    pub fn at(&self, offset: usize) -> u64 {
        self.params + 4 * offset as u64
    }

    /// Address of the gradient at `offset`.
    pub fn grad(&self, offset: usize) -> u64 {
        self.grads + 4 * offset as u64
    }
}

/// Sublayer `l` of a stack (mixer, then feed-forward, per block): its
/// block and its residual pseudo-query and norm gain.
fn part(c: &Ctx<'_>, tape: &StackTape, l: usize) -> (usize, usize, usize) {
    let plan = &c.layout.stage(tape.stage)[l / 2];
    if l % 2 == 1 {
        (l / 2, plan.ffn_res, plan.ffn_norm)
    } else {
        (l / 2, plan.mix_res, plan.mix_norm)
    }
}

fn keys(c: &Ctx<'_>, tape: &StackTape, s: usize) -> Result<(), GpuError> {
    let src = &tape.sources[s];
    c.dev.warp_rows("norm_forward", c.x.rows, &[A::P(src.v.ptr), A::P(0), int(c.x.d), A::I(1), A::P(src.key.ptr), A::P(src.inv.ptr)])
}

/// Runs the stack on `tape.sources[0].v`, already filled, into `tape.out`.
/// Halted rows of an inference pass at outer step `step`: rows whose exit
/// step (`exit`) precedes it take each sublayer input from that sublayer's
/// input in their exit step (`held[l]`, the addresses of sublayer `l`'s
/// input in every outer step).
#[derive(Clone, Copy)]
pub(super) struct Freeze<'a> {
    pub exit: u64,
    pub step: usize,
    pub held: &'a [Buf<u64>],
}

pub(super) fn forward(c: &Ctx<'_>, tape: &StackTape, freeze: Option<Freeze<'_>>) -> Result<(), GpuError> {
    let (dev, rows, d) = (c.dev, c.x.rows, c.x.d);
    keys(c, tape, 0)?;
    for (l, sub) in tape.subs.iter().enumerate() {
        let (b, res, norm) = part(c, tape, l);
        dev.warp_rows("mix_forward", rows, &[A::P(tape.vals.ptr), A::P(tape.keys.ptr), int(l + 1), A::P(c.at(res)), int(d), A::P(sub.h.ptr), A::P(sub.alpha.ptr)])?;
        dev.warp_rows("norm_forward", rows, &[A::P(sub.h.ptr), A::P(c.at(norm)), int(d), A::I(1), A::P(sub.hn.y.ptr), A::P(sub.hn.inv.ptr)])?;
        if let Some(f) = freeze {
            dev.each("freeze_rows", rows * d, &[A::P(sub.hn.y.ptr), A::P(f.held[l].ptr), A::P(f.exit), int(f.step), long(rows * d), int(d)])?;
        }
        let (plan, out) = (&c.layout.stage(tape.stage)[b], tape.sources[l + 1].v.ptr);
        match &sub.mix {
            Mix::Ffn(t) => ffn_forward(c, plan.ffn, sub.hn.y.ptr, t, out)?,
            Mix::Attention(t) => attention::forward(c, plan, sub.hn.y.ptr, t, out)?,
            Mix::Delta(t) => delta::forward(c, &plan.mixer_tensors, sub.hn.y.ptr, t, out)?,
        }
        keys(c, tape, l + 1)?;
    }
    let m = tape.sources.len();
    let out_w = c.layout.stage_out[tape.stage as usize];
    dev.warp_rows("mix_forward", rows, &[A::P(tape.vals.ptr), A::P(tape.keys.ptr), int(m), A::P(c.at(out_w)), int(d), A::P(tape.out.ptr), A::P(tape.out_alpha.ptr)])
}

/// Moves source `i`'s key gradient into its value gradient.
fn settle(c: &Ctx<'_>, tape: &StackTape, s: &Scratch, i: usize) -> Result<(), GpuError> {
    let src = &tape.sources[i];
    let args = [A::P(s.dkey[i].ptr), A::P(src.v.ptr), A::P(src.inv.ptr), A::P(0), int(c.x.d), A::I(1), A::I(1), A::P(s.dv[i].ptr), A::P(0)];
    c.dev.warp_rows("norm_backward", c.x.rows, &args)
}

/// Adjoint of [`forward`] for the output gradient `dout`: adds parameter
/// gradients and returns the address of the input gradient (`s.dv[0]`,
/// valid until the next call).
pub(super) fn backward(c: &Ctx<'_>, tape: &StackTape, dout: u64, s: &Scratch) -> Result<u64, GpuError> {
    let (dev, rows, d) = (c.dev, c.x.rows, c.x.d);
    let m = tape.sources.len();
    for i in 0..m {
        dev.zero(s.dv[i].ptr, rows * d)?;
        dev.zero(s.dkey[i].ptr, rows * d)?;
    }
    let mix = |dh: u64, w: usize, alpha: u64, count: usize| -> Result<(), GpuError> {
        let args = [A::P(dh), A::P(c.at(w)), A::P(tape.vals.ptr), A::P(tape.keys.ptr), A::P(alpha), int(count), int(d), A::P(s.dvals.ptr), A::P(s.dkeys.ptr), A::P(s.contrib.ptr)];
        dev.rows("mix_backward", rows, &args)?;
        dev.colsum(rows, d, s.contrib.ptr, c.grad(w), None)
    };
    mix(dout, c.layout.stage_out[tape.stage as usize], tape.out_alpha.ptr, m)?;
    for (l, sub) in tape.subs.iter().enumerate().rev() {
        settle(c, tape, s, l + 1)?;
        let (b, res, norm) = part(c, tape, l);
        let (plan, dv, hn) = (&c.layout.stage(tape.stage)[b], s.dv[l + 1].ptr, sub.hn.y.ptr);
        match &sub.mix {
            Mix::Ffn(t) => ffn_backward(c, plan.ffn, hn, t, dv, s.dx.ptr, s)?,
            Mix::Attention(t) => attention::backward(c, plan, hn, t, dv, s.dx.ptr, s)?,
            Mix::Delta(t) => delta::backward(c, &plan.mixer_tensors, hn, t, dv, s.dx.ptr, s)?,
        }
        let args = [A::P(s.dx.ptr), A::P(sub.h.ptr), A::P(sub.hn.inv.ptr), A::P(c.at(norm)), int(d), A::I(1), A::I(0), A::P(s.dh.ptr), A::P(s.contrib.ptr)];
        dev.warp_rows("norm_backward", rows, &args)?;
        dev.colsum(rows, d, s.contrib.ptr, c.grad(norm), None)?;
        mix(s.dh.ptr, res, sub.alpha.ptr, l + 1)?;
    }
    settle(c, tape, s, 0)?;
    Ok(s.dv[0].ptr)
}

/// Adaptive SwiGLU `(Swish_β(x W_g) ⊙ x W_u) W_d`; `off`: `w_gate`, `w_up`,
/// `w_down`, `beta`. Writes `out` (`rows × d`).
fn ffn_forward(c: &Ctx<'_>, off: [usize; 4], hn: u64, t: &FfnTape, out: u64) -> Result<(), GpuError> {
    let (dev, rows, d, f) = (c.dev, c.x.rows, c.x.d, c.x.f);
    dev.mm((rows, d, f), hn, c.at(off[0]), t.gate.ptr, false)?;
    dev.mm((rows, d, f), hn, c.at(off[1]), t.up.ptr, false)?;
    dev.each("swiglu_forward", rows * f, &[A::P(t.gate.ptr), A::P(t.up.ptr), A::P(c.at(off[3])), int(f), long(rows * f), A::P(t.hidden.ptr)])?;
    dev.mm((rows, f, d), t.hidden.ptr, c.at(off[2]), out, false)
}

/// Adjoint of [`ffn_forward`]: adds the parameter gradients and overwrites
/// `dx` with the input gradient.
fn ffn_backward(c: &Ctx<'_>, off: [usize; 4], hn: u64, t: &FfnTape, dout: u64, dx: u64, s: &Scratch) -> Result<(), GpuError> {
    let (dev, rows, d, f) = (c.dev, c.x.rows, c.x.d, c.x.f);
    let (dh, dgate, dup) = (s.w[0].ptr, s.w[1].ptr, s.w[2].ptr);
    dev.mm_dx((rows, f, d), dout, c.at(off[2]), dh, false)?;
    dev.mm_dw((rows, f, d), t.hidden.ptr, dout, c.grad(off[2]))?;
    let args = [A::P(dh), A::P(t.gate.ptr), A::P(t.up.ptr), A::P(c.at(off[3])), int(f), long(rows * f), A::P(dgate), A::P(dup), A::P(s.contrib.ptr)];
    dev.each("swiglu_backward", rows * f, &args)?;
    dev.colsum(rows, f, s.contrib.ptr, c.grad(off[3]), None)?;
    dev.mm_dx((rows, d, f), dgate, c.at(off[0]), dx, false)?;
    dev.mm_dx((rows, d, f), dup, c.at(off[1]), dx, true)?;
    dev.mm_dw((rows, d, f), hn, dgate, c.grad(off[0]))?;
    dev.mm_dw((rows, d, f), hn, dup, c.grad(off[1]))
}

/// Whether a stack contains the mixer (for the scratch it needs).
pub(super) fn uses(layout: &BackboneLayout, mixer: Mixer) -> bool {
    layout.stages.iter().flatten().any(|b| b.mixer == mixer)
}
