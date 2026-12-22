// SPDX-License-Identifier: Apache-2.0
//! Saved activations of one stack application (its tape) and the backward
//! scratch shared by every application. Each tape holds its sources (the
//! stack's input and every sublayer output, with the RMS-normalized keys of
//! the depth mixtures) and each sublayer's mixture, normalized input and
//! mixer activations. Sizes are fixed by the engine's batch shape.

use crate::backbone::{BackboneLayout, Mixer, Stage};

use super::super::{Buf, GpuError};
use super::delta::{scan_shape, state_floats};
use super::device::Dev;
use super::stack::uses;

/// Tokens per segment of the recurrence's scan (kernels/scan.cu
/// `SEGMENT`): it stores the states at the end of each, and its adjoint
/// recomputes one segment of states at a time from them.
pub(super) const SEGMENT: usize = 16;

/// The batch shape and every width the kernels use.
#[derive(Debug, Clone, Copy)]
pub(super) struct Dims {
    pub seqs: usize,
    pub t: usize,
    pub rows: usize,
    pub d: usize,
    pub f: usize,
    pub vocab: usize,
    /// Attention: query heads, key/value heads, head width.
    pub heads: usize,
    pub kvh: usize,
    pub dim: usize,
    /// Gated DeltaNet-2: heads, key and value widths, convolution taps.
    pub gh: usize,
    pub gk: usize,
    pub gv: usize,
    pub taps: usize,
}

impl Dims {
    pub fn new(layout: &BackboneLayout, seqs: usize) -> Self {
        let c = &layout.config;
        let (a, g) = (c.attention, c.delta);
        let t = c.ctx;
        Dims { seqs, t, rows: seqs * t, d: c.d_model, f: c.d_ff, vocab: c.vocab, heads: a.heads, kvh: a.kv_heads, dim: a.head_dim, gh: g.heads, gk: g.key_dim, gv: g.value_dim, taps: g.conv }
    }

    pub fn hq(&self) -> usize {
        self.heads * self.dim
    }

    pub fn hkv(&self) -> usize {
        self.kvh * self.dim
    }

    pub fn hk(&self) -> usize {
        self.gh * self.gk
    }

    pub fn hv(&self) -> usize {
        self.gh * self.gv
    }

    /// The widest activation row of any sublayer.
    pub fn wide(&self) -> usize {
        [self.d, self.f, self.hq(), self.hkv(), self.hk(), self.hv()].into_iter().max().unwrap_or(1)
    }

    /// Attention probabilities of the batch (seqs × heads × T × T).
    pub fn probs(&self) -> usize {
        self.seqs * self.heads * self.t * self.t
    }

    /// The scan's stored states: per sequence and head, the state and the
    /// branch state at the end of every segment.
    pub fn keep(&self) -> Result<usize, GpuError> {
        Ok(self.seqs * self.gh * self.t.div_ceil(SEGMENT) * 2 * state_floats(self)?)
    }

    /// The adjoint's recomputed states: one segment per sequence and head.
    pub fn segment(&self) -> Result<usize, GpuError> {
        Ok(self.seqs * self.gh * SEGMENT * state_floats(self)?)
    }

    /// The adjoint's four sums per key channel, row, head and block of
    /// value columns.
    pub fn partials(&self) -> Result<usize, GpuError> {
        Ok(self.rows * self.gh * scan_shape(self)?.blocks * 4 * self.gk)
    }
}

/// A stack output with its key rows and their inverse norms.
pub(super) struct Source {
    pub v: Buf<f32>,
    pub key: Buf<f32>,
    pub inv: Buf<f32>,
}

impl Source {
    fn new(dev: &mut Dev, x: &Dims) -> Result<Self, GpuError> {
        Ok(Self { v: dev.buf(x.rows * x.d)?, key: dev.buf(x.rows * x.d)?, inv: dev.buf(x.rows)? })
    }
}

/// A buffer and the inverse norms of its rows.
pub(super) struct Normed {
    pub y: Buf<f32>,
    pub inv: Buf<f32>,
}

impl Normed {
    pub fn new(dev: &mut Dev, rows: usize, width: usize) -> Result<Self, GpuError> {
        Ok(Self { y: dev.buf(rows * width)?, inv: dev.buf(rows)? })
    }
}

pub(super) struct AttnTape {
    /// q, k, v and the gate pre-activation.
    pub proj: [Buf<f32>; 4],
    pub qn: Normed,
    pub kn: Normed,
    pub qr: Buf<f32>,
    pub kr: Buf<f32>,
    pub probs: Buf<f32>,
    pub y: Buf<f32>,
    pub gated: Buf<f32>,
}

pub(super) struct DeltaTape {
    /// Pre-activations of the seven input projections (delta.rs order).
    pub pre: Vec<Buf<f32>>,
    /// Convolution outputs of q, k and v.
    pub conv: Vec<Buf<f32>>,
    pub qa: Buf<f32>,
    pub qn: Normed,
    pub ka: Buf<f32>,
    pub kn: Normed,
    pub v: Buf<f32>,
    pub erase: Buf<f32>,
    pub write: Buf<f32>,
    pub u: Buf<f32>,
    pub decay: Buf<f32>,
    pub alpha: Buf<f32>,
    /// The scan's stored states (`Dims::keep`).
    pub keep: Buf<f32>,
    pub o: Buf<f32>,
    pub r: Buf<f32>,
    pub on: Normed,
    pub gated: Buf<f32>,
}

pub(super) struct FfnTape {
    pub gate: Buf<f32>,
    pub up: Buf<f32>,
    pub hidden: Buf<f32>,
}

pub(super) enum Mix {
    Attention(Box<AttnTape>),
    Delta(Box<DeltaTape>),
    Ffn(FfnTape),
}

pub(super) struct Sub {
    pub alpha: Buf<f32>,
    pub h: Buf<f32>,
    pub hn: Normed,
    pub mix: Mix,
}

pub(super) struct StackTape {
    pub stage: Stage,
    pub sources: Vec<Source>,
    /// Device tables of the sources' value and key addresses.
    pub vals: Buf<u64>,
    pub keys: Buf<u64>,
    pub subs: Vec<Sub>,
    pub out_alpha: Buf<f32>,
    pub out: Buf<f32>,
}

impl StackTape {
    pub fn new(dev: &mut Dev, layout: &BackboneLayout, stage: Stage, x: &Dims) -> Result<Self, GpuError> {
        let plans = layout.stage(stage);
        let m = 1 + 2 * plans.len();
        let mut sources = Vec::with_capacity(m);
        for _ in 0..m {
            sources.push(Source::new(dev, x)?);
        }
        let mut subs = Vec::with_capacity(2 * plans.len());
        for (l, plan) in plans.iter().flat_map(|p| [Some(p.mixer), None]).enumerate() {
            let mix = match plan {
                None => Mix::Ffn(FfnTape { gate: dev.buf(x.rows * x.f)?, up: dev.buf(x.rows * x.f)?, hidden: dev.buf(x.rows * x.f)? }),
                Some(Mixer::Attention) => {
                    let (hq, hkv) = (x.hq(), x.hkv());
                    let proj = [dev.buf(x.rows * hq)?, dev.buf(x.rows * hkv)?, dev.buf(x.rows * hkv)?, dev.buf(x.rows * hq)?];
                    let (qn, kn) = (Normed::new(dev, x.rows * x.heads, x.dim)?, Normed::new(dev, x.rows * x.kvh, x.dim)?);
                    let (qr, kr, probs) = (dev.buf(x.rows * hq)?, dev.buf(x.rows * hkv)?, dev.buf(x.probs())?);
                    Mix::Attention(Box::new(AttnTape { proj, qn, kn, qr, kr, probs, y: dev.buf(x.rows * hq)?, gated: dev.buf(x.rows * hq)? }))
                }
                Some(Mixer::Delta) => Mix::Delta(Box::new(DeltaTape::new(dev, x)?)),
            };
            subs.push(Sub { alpha: dev.buf(x.rows * (l + 1))?, h: dev.buf(x.rows * x.d)?, hn: Normed::new(dev, x.rows, x.d)?, mix });
        }
        let vals = dev.upload(&sources.iter().map(|s| s.v.ptr).collect::<Vec<u64>>())?;
        let keys = dev.upload(&sources.iter().map(|s| s.key.ptr).collect::<Vec<u64>>())?;
        Ok(Self { stage, sources, vals, keys, subs, out_alpha: dev.buf(x.rows * m)?, out: dev.buf(x.rows * x.d)? })
    }
}

impl DeltaTape {
    fn new(dev: &mut Dev, x: &Dims) -> Result<Self, GpuError> {
        let (hk, hv, rows) = (x.hk(), x.hv(), x.rows);
        let mut pre = Vec::new();
        for w in [hk, hk, hv, hk, hv, hk, hv] {
            pre.push(dev.buf(rows * w)?);
        }
        let mut conv = Vec::new();
        for w in [hk, hk, hv] {
            conv.push(dev.buf(rows * w)?);
        }
        Ok(Self {
            pre,
            conv,
            qa: dev.buf(rows * hk)?,
            qn: Normed::new(dev, rows * x.gh, x.gk)?,
            ka: dev.buf(rows * hk)?,
            kn: Normed::new(dev, rows * x.gh, x.gk)?,
            v: dev.buf(rows * hv)?,
            erase: dev.buf(rows * hk)?,
            write: dev.buf(rows * hv)?,
            u: dev.buf(rows * hk)?,
            decay: dev.buf(rows * hk)?,
            alpha: dev.buf(rows * hk)?,
            keep: dev.buf(x.keep()?)?,
            o: dev.buf(rows * hv)?,
            r: dev.buf(rows * hv)?,
            on: Normed::new(dev, rows * x.gh, x.gv)?,
            gated: dev.buf(rows * hv)?,
        })
    }
}

/// Backward scratch, reused by every stack application in turn: the
/// gradients of a stack's sources (with their address tables), general
/// buffers of the widest activation row, per-row parameter gradients, and
/// the attention and recurrence gradients of a whole batch.
pub(super) struct Scratch {
    pub dv: Vec<Buf<f32>>,
    pub dkey: Vec<Buf<f32>>,
    pub dvals: Buf<u64>,
    pub dkeys: Buf<u64>,
    /// A mixer's input gradient and the gradient of its normalized input.
    pub dx: Buf<f32>,
    pub dh: Buf<f32>,
    pub w: Vec<Buf<f32>>,
    pub contrib: Buf<f32>,
    pub dprobs: Buf<f32>,
    /// The recurrence adjoint's recomputed segment states, and its sums per
    /// block of value columns.
    pub seg: Buf<f32>,
    pub part: Buf<f32>,
}

/// General scratch buffers per sublayer backward (delta.rs needs the most).
const WIDE: usize = 16;

impl Scratch {
    pub fn new(dev: &mut Dev, layout: &BackboneLayout, x: &Dims) -> Result<Self, GpuError> {
        let m = 1 + 2 * layout.stages.iter().map(Vec::len).max().unwrap_or(0);
        let (mut dv, mut dkey, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..m {
            dv.push(dev.buf(x.rows * x.d)?);
            dkey.push(dev.buf(x.rows * x.d)?);
        }
        for _ in 0..WIDE {
            w.push(dev.buf(x.rows * x.wide())?);
        }
        let dvals = dev.upload(&dv.iter().map(|b| b.ptr).collect::<Vec<u64>>())?;
        let dkeys = dev.upload(&dkey.iter().map(|b| b.ptr).collect::<Vec<u64>>())?;
        let contrib = dev.buf((x.rows * x.wide()).max(x.seqs * x.wide() * x.taps))?;
        let dprobs = dev.buf(if uses(layout, Mixer::Attention) { x.probs() } else { 1 })?;
        let delta = uses(layout, Mixer::Delta);
        let seg = dev.buf(if delta { x.segment()? } else { 1 })?;
        let part = dev.buf(if delta { x.partials()? } else { 1 })?;
        Ok(Self { dv, dkey, dvals, dkeys, dx: dev.buf(x.rows * x.d)?, dh: dev.buf(x.rows * x.d)?, w, contrib, dprobs, seg, part })
    }
}
