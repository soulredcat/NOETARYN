// SPDX-License-Identifier: Apache-2.0
//! Gated grouped-query attention on the device, with QK-Norm, RoPE within
//! the window or NoPE over the causal context, and the per-element output
//! gate, and its adjoint (crate::backbone's attention.rs). The core
//! (kernels/attend.cu) is exact attention tile by tile with an online
//! softmax: it keeps each query's log-sum-exp instead of its probabilities,
//! and the adjoint rebuilds them from it.

use cudarc::driver::LaunchConfig;

use crate::backbone::BlockPlan;

use super::super::{int, long, GpuError, A};
use super::device::Dev;
use super::stack::Ctx;
use super::tape::{AttnTape, Scratch};

/// Rows per block and per staged tile (kernels/attend.cu `AROWS`).
const ROWS: usize = 32;
/// Threads per block (`ATHREADS`).
const THREADS: u32 = 128;
/// Head dimension, at most: 16 threads of a row block hold `ACOLS` = 4
/// output columns each. At this width every kernel's shared memory stays
/// within the 48 KiB a block may use without opting in.
const MAX_DIM: usize = 64;

/// Dynamic shared bytes of attend_forward, attend_dq and attend_dkv: tiles
/// of rows padded to `dim + 1`, tiles of scores padded to `ROWS + 1`, and
/// attend_dkv's staged log-sum-exps and deltas.
fn shared(dim: usize) -> [usize; 3] {
    let (tile, scores) = (ROWS * (dim + 1), ROWS * (ROWS + 1));
    [3 * tile + scores, 4 * tile + scores, 4 * tile + 2 * scores + 2 * ROWS].map(|floats| 4 * floats)
}

/// Refuses head dimensions the attention kernels do not hold.
pub(super) fn fits(dim: usize) -> Result<(), GpuError> {
    match dim <= MAX_DIM {
        true => Ok(()),
        false => Err(GpuError(format!("the device attention holds at most {MAX_DIM} dimensions per head; a head has {dim}"))),
    }
}

/// The attention core's shape and the slots' visibility: each row's slot
/// position and hole, and the window (none when negative).
#[derive(Clone, Copy)]
pub(super) struct Core {
    pub pos: u64,
    pub hole0: u64,
    pub hole1: u64,
    pub seqs: usize,
    pub t: usize,
    pub heads: usize,
    pub kvh: usize,
    pub dim: usize,
    pub window: i32,
}

impl Core {
    fn new(c: &Ctx<'_>, plan: &BlockPlan) -> Self {
        let (m, x) = (&c.meta, c.x);
        let window = if plan.rope { c.layout.config.attention.window as i32 } else { -1 };
        Self { pos: m.pos.ptr, hole0: m.hole0.ptr, hole1: m.hole1.ptr, seqs: x.seqs, t: x.t, heads: x.heads, kvh: x.kvh, dim: x.dim, window }
    }

    /// The arguments every core kernel takes after its inputs.
    fn args(&self) -> [A; 9] {
        let scale = 1.0 / (self.dim as f32).sqrt();
        [A::P(self.pos), A::P(self.hole0), A::P(self.hole1), int(self.t), int(self.heads), int(self.kvh), int(self.dim), A::I(self.window), A::F(scale)]
    }

    /// One block per tile of `ROWS` rows, head (of `heads`) and sequence.
    fn tiles(&self, heads: usize, shared: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (self.t.div_ceil(ROWS) as u32, heads as u32, self.seqs as u32), block_dim: (THREADS, 1, 1), shared_mem_bytes: shared as u32 }
    }
}

/// The core on rotated queries and keys and values `[q, k, v]`: writes the
/// outputs `y` and each query's log-sum-exp `lse` (`rows × heads`).
pub(super) fn core_forward(dev: &Dev, c: &Core, qkv: [u64; 3], y: u64, lse: u64) -> Result<(), GpuError> {
    dev.launch("attend_forward", c.tiles(c.heads, shared(c.dim)[0]), &[&qkv.map(A::P)[..], &c.args(), &[A::P(y), A::P(lse)]].concat())
}

/// Adjoint of [`core_forward`] for the output gradient `dy`: overwrites the
/// gradients `[dq, dk, dv]`; `delta` (`rows × heads`) is scratch.
pub(super) fn core_backward(dev: &Dev, c: &Core, [q, k, v]: [u64; 3], (y, lse): (u64, u64), dy: u64, delta: u64, [dq, dk, dv]: [u64; 3]) -> Result<(), GpuError> {
    let n = c.seqs * c.t * c.heads;
    dev.each("attend_delta", n, &[A::P(dy), A::P(y), long(n), int(c.dim), A::P(delta)])?;
    let (inputs, sh) = ([q, k, v, dy, lse, delta].map(A::P), shared(c.dim));
    dev.launch("attend_dq", c.tiles(c.heads, sh[1]), &[&inputs[..], &c.args(), &[A::P(dq)]].concat())?;
    dev.launch("attend_dkv", c.tiles(c.kvh, sh[2]), &[&inputs[..], &c.args(), &[A::P(dk), A::P(dv)]].concat())
}

/// Rotates `x` (`rows × heads × dim`) by `sign` times the RoPE angles.
fn rope(c: &Ctx<'_>, x: u64, heads: usize, sign: f32) -> Result<(), GpuError> {
    let n = c.x.rows * heads * c.x.dim / 2;
    c.dev.each("rope", n, &[A::P(x), A::P(c.meta.rope.ptr), A::P(c.meta.pos.ptr), long(n), int(heads), int(c.x.dim), A::F(sign)])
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
    core_forward(dev, &Core::new(c, plan), [t.qr.ptr, t.kr.ptr, t.proj[2].ptr], t.y.ptr, t.lse.ptr)?;
    dev.each("gate_forward", rows * hq, &[A::P(t.y.ptr), A::P(t.proj[3].ptr), long(rows * hq), A::I(0), A::P(t.gated.ptr)])?;
    dev.mm((rows, hq, d), t.gated.ptr, c.at(off[4]), out, false)
}

/// Adds the parameter gradients and overwrites `dx` with the input gradient.
pub(super) fn backward(c: &Ctx<'_>, plan: &BlockPlan, hn: u64, t: &AttnTape, dout: u64, dx: u64, s: &Scratch) -> Result<(), GpuError> {
    let (dev, x, off) = (c.dev, c.x, &plan.mixer_tensors);
    let (rows, d, hq, hkv) = (x.rows, x.d, x.hq(), x.hkv());
    let w = |i: usize| s.w[i].ptr;
    let (dgated, dy, dgate, dqr, dkr, dv, dq, dk, delta) = (w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7), w(8));
    dev.mm_dx((rows, hq, d), dout, c.at(off[4]), dgated, false)?;
    dev.mm_dw((rows, hq, d), t.gated.ptr, dout, c.grad(off[4]))?;
    dev.each("gate_backward", rows * hq, &[A::P(dgated), A::P(t.y.ptr), A::P(t.proj[3].ptr), long(rows * hq), A::I(0), A::P(dy), A::P(dgate)])?;
    core_backward(dev, &Core::new(c, plan), [t.qr.ptr, t.kr.ptr, t.proj[2].ptr], (t.y.ptr, t.lse.ptr), dy, delta, [dqr, dkr, dv])?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_widest_head_fits_shared_memory() {
        let most = shared(MAX_DIM).into_iter().max().unwrap_or(0);
        assert!(most <= 48 * 1024, "{most}");
    }
}
