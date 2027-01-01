// SPDX-License-Identifier: Apache-2.0
//! The Gated DeltaNet-2 state recurrence on the device in its chunkwise
//! form (BACKBONE.md, P2c), the device side of crate::backbone's
//! chunked.rs. Forward (kernels/chunk_forward.cu): every chunk's
//! coefficients at once, then the chunks of each sequence in order, which
//! pass only the state of the row before a chunk and the branch state, then
//! every chunk's outputs at once. Adjoint (kernels/chunk_adjoint.cu): the
//! coefficients again, the chunks in reverse with the two state gradients,
//! then every chunk's input gradients at once. The sequential depth is the
//! number of chunks, not of tokens.

use cudarc::driver::LaunchConfig;

use crate::backbone::{BackboneLayout, Mixer};

use super::super::{int, Buf, GpuError, A};
use super::device::Dev;
use super::stack::uses;
use super::tape::Dims;

/// Rows per chunk (kernels/chunk.cuh `CHUNK`).
const CHUNK: usize = 16;
/// Threads per block of every chunk kernel (`CHUNK_THREADS`).
const THREADS: u32 = 128;
/// Value columns per block of the sequential kernels (`COLS`) and per tile
/// of the adjoint's sums over value columns (`TILE`).
const COLS: usize = 8;
const TILE: usize = 8;
/// Key channels per head, at most (`MAX_KEY`): one thread per channel in
/// the adjoint. At this width every kernel's shared memory stays within
/// the 48 KiB a block may use without opting in.
const MAX_KEY: usize = 128;

/// Dynamic shared bytes of chunk_prepare, chunk_states, chunk_outputs,
/// chunk_adjoint_states and chunk_adjoint for `k` key channels.
fn shared(k: usize) -> [usize; 5] {
    let (c, cc) = (CHUNK * k, CHUNK * CHUNK);
    [3 * c + 2 * cc, 2 * k * COLS + 3 * c + CHUNK * COLS + 2 * k, c + cc, 2 * k * COLS + 4 * c + 2 * cc + 3 * CHUNK * COLS + 2 * k, (4 * k * (TILE + 1) + 3 * CHUNK * TILE).max(4 * c)].map(|floats| 4 * floats)
}

fn chunks(x: &Dims) -> usize {
    x.seqs * x.gh * x.t.div_ceil(CHUNK)
}

/// One block per chunk.
fn per_chunk(x: &Dims, shared: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (chunks(x) as u32, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: shared as u32 }
}

/// One block per sequence, head and block of value columns.
fn per_columns(x: &Dims, shared: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: ((x.seqs * x.gh * x.gv.div_ceil(COLS)) as u32, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: shared as u32 }
}

/// What the adjoint keeps of one application: each chunk's two entry
/// states (`[chunk][2][K][V]`) and every innovation (`rows × heads × V`).
pub(super) struct RecurTape {
    pub entries: Buf<f32>,
    pub delta: Buf<f32>,
}

impl RecurTape {
    pub fn new(dev: &mut Dev, x: &Dims) -> Result<Self, GpuError> {
        Ok(Self { entries: dev.buf(chunks(x) * 2 * x.gk * x.gv)?, delta: dev.buf(x.rows * x.hv())? })
    }
}

/// The coefficients chunk_prepare writes, the innovations' gradients and
/// each chunk's output-state gradients, shared by every application in
/// turn.
pub(super) struct RecurScratch {
    lg: Buf<f32>,
    qg: Buf<f32>,
    bkg: Buf<f32>,
    ut: Buf<f32>,
    wt: Buf<f32>,
    tm: Buf<f32>,
    am: Buf<f32>,
    kl: Buf<f32>,
    kb: Buf<f32>,
    gl: Buf<f32>,
    gb: Buf<f32>,
    dr: Buf<f32>,
    dends: Buf<f32>,
}

impl RecurScratch {
    pub fn new(dev: &mut Dev, layout: &BackboneLayout, x: &Dims) -> Result<Self, GpuError> {
        let used = uses(layout, Mixer::Delta);
        if used && x.gk > MAX_KEY {
            return Err(GpuError(format!("the device recurrence holds at most {MAX_KEY} key channels per head; a head has {}", x.gk)));
        }
        let n = |len: usize| if used { len } else { 1 };
        let (keys, values, per) = (n(x.rows * x.hk()), n(x.rows * x.hv()), n(chunks(x)));
        let mut b = |len: usize| dev.buf(len);
        Ok(Self {
            lg: b(keys)?,
            qg: b(keys)?,
            bkg: b(keys)?,
            ut: b(values)?,
            wt: b(keys)?,
            tm: b(per * CHUNK * CHUNK)?,
            am: b(per * CHUNK * CHUNK)?,
            kl: b(keys)?,
            kb: b(keys)?,
            gl: b(per * x.gk)?,
            gb: b(per * x.gk)?,
            dr: b(values)?,
            dends: b(per * 2 * x.gk * x.gv)?,
        })
    }
}

/// Device addresses of the recurrence's inputs, or of their gradients:
/// q, k, the erase gate and α (`rows × heads × K`), v and the write gate
/// (`rows × heads × V`).
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub erase: u64,
    pub write: u64,
    pub alpha: u64,
}

/// Each row's predecessor on its chain (−1: none) and its branch flag
/// (stack.rs `Meta`), from which every kernel builds its chunks' trees.
#[derive(Clone, Copy)]
pub(super) struct Chains {
    pub pred: u64,
    pub branch: u64,
}

/// The chains and the shape, the arguments every kernel takes after its
/// inputs.
fn shape(x: &Dims, ch: Chains) -> [A; 6] {
    [A::P(ch.pred), A::P(ch.branch), int(x.t), int(x.gh), int(x.gk), int(x.gv)]
}

fn prepare(dev: &Dev, x: &Dims, ch: Chains, s: &RecurScratch, i: Inputs) -> Result<(), GpuError> {
    let inputs = [i.q, i.k, i.v, i.erase, i.write, i.alpha].map(A::P);
    let outputs = [&s.lg, &s.qg, &s.bkg, &s.ut, &s.wt, &s.tm, &s.am, &s.kl, &s.kb, &s.gl, &s.gb].map(|b| A::P(b.ptr));
    dev.launch("chunk_prepare", per_chunk(x, shared(x.gk)[0]), &[&inputs[..], &shape(x, ch)[..], &outputs[..]].concat())
}

/// Writes the outputs `out` (`rows × heads × V`) and fills `t`.
pub(super) fn forward(dev: &Dev, x: &Dims, ch: Chains, s: &RecurScratch, i: Inputs, t: &RecurTape, out: u64) -> Result<(), GpuError> {
    let sh = shared(x.gk);
    prepare(dev, x, ch, s, i)?;
    let inputs = [&s.ut, &s.wt, &s.kl, &s.kb, &s.gl, &s.gb].map(|b| A::P(b.ptr));
    dev.launch("chunk_states", per_columns(x, sh[1]), &[&inputs[..], &shape(x, ch)[..], &[A::P(t.delta.ptr), A::P(t.entries.ptr)][..]].concat())?;
    let inputs = [s.qg.ptr, s.am.ptr, t.delta.ptr, t.entries.ptr].map(A::P);
    dev.launch("chunk_outputs", per_chunk(x, sh[2]), &[&inputs[..], &shape(x, ch)[..], &[A::P(out)][..]].concat())
}

/// Adjoint of [`forward`] for the output gradient `dout`: overwrites the
/// input gradients `g`.
pub(super) fn backward(dev: &Dev, x: &Dims, ch: Chains, s: &RecurScratch, i: Inputs, t: &RecurTape, (dout, g): (u64, Inputs)) -> Result<(), GpuError> {
    let sh = shared(x.gk);
    prepare(dev, x, ch, s, i)?;
    let inputs = [dout, i.v, i.write, s.qg.ptr, s.bkg.ptr, s.tm.ptr, s.am.ptr, s.kl.ptr, s.kb.ptr, s.gl.ptr, s.gb.ptr].map(A::P);
    let outputs = [s.dr.ptr, s.dends.ptr, g.write, g.v].map(A::P);
    dev.launch("chunk_adjoint_states", per_columns(x, sh[3]), &[&inputs[..], &shape(x, ch)[..], &outputs[..]].concat())?;
    let inputs = [dout, i.q, i.k, i.erase, i.alpha, s.lg.ptr, t.delta.ptr, s.dr.ptr, t.entries.ptr, s.dends.ptr].map(A::P);
    let outputs = [g.q, g.k, g.erase, g.alpha].map(A::P);
    dev.launch("chunk_adjoint", per_chunk(x, sh[4]), &[&inputs[..], &shape(x, ch)[..], &outputs[..]].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Static shared memory: the chunk's tree; the adjoint's pair gradients.
    const TREE: usize = 4 * (3 * CHUNK + 1);
    const PAIRS: usize = 2 * 4 * CHUNK * CHUNK;

    #[test]
    fn the_widest_head_fits_shared_memory() {
        let most = shared(MAX_KEY).into_iter().max().unwrap_or(0);
        assert!(most + TREE + PAIRS <= 48 * 1024, "{most}");
    }
}
