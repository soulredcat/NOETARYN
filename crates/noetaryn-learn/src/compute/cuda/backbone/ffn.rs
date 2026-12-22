// SPDX-License-Identifier: Apache-2.0
//! Adaptive SwiGLU on the device: `(Swish_β(x W_g) ⊙ x W_u) W_d` and its
//! adjoint (crate::backbone's ffn.rs).

use super::super::{int, long, GpuError, A};
use super::stack::Ctx;
use super::tape::{FfnTape, Scratch};

/// `off`: `w_gate`, `w_up`, `w_down`, `beta`. Writes `out` (`rows × d`).
pub(super) fn forward(c: &Ctx<'_>, off: [usize; 4], hn: u64, t: &FfnTape, out: u64) -> Result<(), GpuError> {
    let (dev, rows, d, f) = (c.dev, c.x.rows, c.x.d, c.x.f);
    dev.mm((rows, d, f), hn, c.at(off[0]), t.gate.ptr, false)?;
    dev.mm((rows, d, f), hn, c.at(off[1]), t.up.ptr, false)?;
    dev.each("swiglu_forward", rows * f, &[A::P(t.gate.ptr), A::P(t.up.ptr), A::P(c.at(off[3])), int(f), long(rows * f), A::P(t.hidden.ptr)])?;
    dev.mm((rows, f, d), t.hidden.ptr, c.at(off[2]), out, false)
}

/// Adds the parameter gradients and overwrites `dx` with the input gradient.
pub(super) fn backward(c: &Ctx<'_>, off: [usize; 4], hn: u64, t: &FfnTape, dout: u64, dx: u64, s: &Scratch) -> Result<(), GpuError> {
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
