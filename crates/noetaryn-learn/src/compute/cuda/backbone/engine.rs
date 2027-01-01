// SPDX-License-Identifier: Apache-2.0
//! The backbone engine: forward and backward of a batch of windows on the
//! device, matching crate::backbone's network.rs. The RMS-normalized
//! embedding feeds the prelude; each outer step applies the core `inner`
//! times to the reasoning latent and once to the answer latent; the coda,
//! the tied head and the exit gate read the answer latent; the
//! multi-objective loss covers every outer step.

use std::sync::Arc;

use cudarc::driver::CudaStream;

use crate::backbone::{predecessors, BackboneLayout, Loss, Objective, Stage};
use crate::model::slots;
use crate::training::IGNORE_TARGET;

use super::super::{err, int, long, Buf, GpuError, A};
use super::device::Dev;
use super::infer::Halt;
use super::recur::RecurScratch;
use super::stack::{self, Ctx, Freeze, Meta};
use super::tape::{Dims, Normed, Scratch, StackTape};

/// Limits of the kernels (rows.cu).
const MAX_SOURCES: usize = 64;
const MAX_STEPS: usize = 16;

/// Per outer step: the coda, the head's normalized rows, the gate's
/// normalized answer latent.
pub(super) struct Outer {
    pub coda: StackTape,
    head: Normed,
    yk: Normed,
}

/// Batch inputs and the activations outside the stacks.
pub(super) struct Batch {
    tok: Buf<i32>,
    pub target: Buf<i32>,
    /// Rows of each distinct token, for the embedding gradient.
    order: Buf<i32>,
    start: Buf<i32>,
    ids: Buf<i32>,
    raw: Buf<f32>,
    x0: Normed,
    zero: Buf<f32>,
    pub lambda: Buf<f32>,
    dlambda: Buf<f32>,
    pub logits: Buf<f32>,
    loss: Buf<f32>,
}

/// Gradient accumulators of the latents and the head's scratch.
struct Back {
    dy: Buf<f32>,
    dz: Buf<f32>,
    de: Buf<f32>,
    dyj: Buf<f32>,
    dhn: Buf<f32>,
    dc: Buf<f32>,
    dyk: Buf<f32>,
    dzh: Buf<f32>,
}

/// FP32 forward and backward of the backbone on batches of `seqs` windows
/// of `ctx + 1` tokens. Every reduction has a fixed order, so a gradient is
/// reproducible on the same device and libraries.
pub struct BackboneEngine {
    pub(super) dev: Dev,
    pub(super) layout: BackboneLayout,
    pub(super) x: Dims,
    pub(super) meta: Meta,
    prelude: StackTape,
    /// Core applications in order: per outer step `inner` on z, then one on y.
    pub(super) core: Vec<StackTape>,
    pub(super) outer: Vec<Outer>,
    scratch: Scratch,
    pub(super) recur: RecurScratch,
    pub(super) batch: Batch,
    back: Back,
}

impl std::fmt::Debug for BackboneEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackboneEngine").field("x", &self.x).field("bytes", &self.dev.bytes).finish_non_exhaustive()
    }
}

impl BackboneEngine {
    /// Compiles the kernels and allocates every buffer for batches of `seqs`
    /// windows of `layout`.
    pub fn new(stream: Arc<CudaStream>, layout: &BackboneLayout, seqs: usize) -> Result<Self, GpuError> {
        let c = &layout.config;
        let x = Dims::new(layout, seqs.max(1));
        let sources = 1 + 2 * layout.stages.iter().map(Vec::len).max().unwrap_or(0);
        if sources > MAX_SOURCES || c.recursion.outer > MAX_STEPS {
            return Err(GpuError(format!("backbone shape beyond the kernels' limits ({MAX_SOURCES} sources, {MAX_STEPS} outer steps)")));
        }
        let mut dev = Dev::new(stream, x.rows * [x.heads, x.kvh, x.gh, 1].into_iter().max().unwrap_or(1))?;
        let half = x.dim / 2;
        let table: Vec<f32> = (0..x.t * half)
            .flat_map(|i| {
                let angle = (i / half) as f64 * c.attention.rope_base.powf(-2.0 * (i % half) as f64 / x.dim as f64);
                [angle.cos() as f32, angle.sin() as f32]
            })
            .collect();
        let ints = |dev: &mut Dev, n: usize| dev.upload(&vec![0i32; n]);
        let meta = Meta { pos: ints(&mut dev, x.rows)?, hole0: ints(&mut dev, x.rows)?, hole1: ints(&mut dev, x.rows)?, pred: ints(&mut dev, x.rows)?, branch: ints(&mut dev, x.rows)?, succ_start: ints(&mut dev, x.rows + 1)?, succ: ints(&mut dev, x.rows * x.taps)?, rope: dev.upload(&table)? };
        let prelude = StackTape::new(&mut dev, layout, Stage::Prelude, &x)?;
        let (r, steps) = (c.recursion, c.recursion.outer);
        let mut core = Vec::new();
        for _ in 0..steps * (r.inner + 1) {
            core.push(StackTape::new(&mut dev, layout, Stage::Core, &x)?);
        }
        let mut outer = Vec::new();
        for _ in 0..steps {
            outer.push(Outer { coda: StackTape::new(&mut dev, layout, Stage::Coda, &x)?, head: Normed::new(&mut dev, x.rows, x.d)?, yk: Normed::new(&mut dev, x.rows, x.d)? });
        }
        let (scratch, recur) = (Scratch::new(&mut dev, layout, &x)?, RecurScratch::new(&mut dev, layout, &x)?);
        let n = x.rows * x.d;
        let batch = Batch {
            tok: ints(&mut dev, x.rows)?,
            target: ints(&mut dev, x.rows)?,
            order: ints(&mut dev, x.rows)?,
            start: ints(&mut dev, x.rows + 1)?,
            ids: ints(&mut dev, x.rows)?,
            raw: dev.buf(n)?,
            x0: Normed::new(&mut dev, x.rows, x.d)?,
            zero: dev.buf(n)?,
            lambda: dev.buf(steps * x.rows)?,
            dlambda: dev.buf(steps * x.rows)?,
            logits: dev.buf(steps * x.rows * x.vocab)?,
            loss: dev.buf(2 * x.rows)?,
        };
        let back = Back { dy: dev.buf(n)?, dz: dev.buf(n)?, de: dev.buf(n)?, dyj: dev.buf(n)?, dhn: dev.buf(n)?, dc: dev.buf(n)?, dyk: dev.buf(n)?, dzh: dev.buf(x.rows)? };
        Ok(Self { dev, layout: layout.clone(), x, meta, prelude, core, outer, scratch, recur, batch, back })
    }

    /// Uploads the tokens, targets, slots and embedding rows of `windows`;
    /// returns the number of distinct tokens and of predicted targets.
    pub(super) fn load(&self, windows: &[Vec<u32>], targets: Option<&[u32]>) -> Result<(usize, usize), GpuError> {
        let (t, rows) = (self.x.t, self.x.rows);
        if windows.len() != self.x.seqs || windows.iter().any(|w| w.len() != t + 1) || targets.is_some_and(|m| m.len() != rows) {
            return Err(GpuError(format!("a batch is {} windows of {} tokens (and {rows} targets)", self.x.seqs, t + 1)));
        }
        let (mut tok, mut target, mut pos, mut hole0, mut hole1, mut pred) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        for (s, w) in windows.iter().enumerate() {
            let slots = slots(self.layout.config.steps, &w[..t]);
            for (i, slot) in slots.iter().enumerate() {
                tok.push(w[i] as i32);
                let next = targets.map_or(w[i + 1], |m| m[s * t + i]);
                target.push(if next == IGNORE_TARGET { -1 } else { next as i32 });
                pos.push(slot.pos as i32);
                hole0.push(slot.hole[0] as i32);
                hole1.push(slot.hole[1] as i32);
            }
            pred.extend(predecessors(&slots).iter().map(|p| p.map_or(-1, |p| (s * t + p) as i32)));
        }
        let branch = super::delta::branches(&pred, t)?;
        let (succ_start, succ) = super::delta::successors(&pred, self.x.taps);
        let mut order: Vec<i32> = (0..rows as i32).collect();
        order.sort_by_key(|&r| (tok[r as usize], r));
        let (mut start, mut ids) = (vec![0i32], vec![]);
        for (k, &r) in order.iter().enumerate() {
            if ids.last() != Some(&tok[r as usize]) {
                if k > 0 {
                    start.push(k as i32);
                }
                ids.push(tok[r as usize]);
            }
        }
        start.push(rows as i32);
        let (m, b) = (&self.meta, &self.batch);
        for (dst, host) in [(&b.tok, &tok), (&b.target, &target), (&m.pos, &pos), (&m.hole0, &hole0), (&m.hole1, &hole1), (&m.pred, &pred), (&m.branch, &branch), (&m.succ_start, &succ_start), (&m.succ, &succ), (&b.order, &order), (&b.start, &start), (&b.ids, &ids)] {
            self.dev.write(dst.ptr, host)?;
        }
        Ok((ids.len(), target.iter().filter(|&&t| t >= 0).count()))
    }

    /// Forward and backward of `windows` (each predicts `w[t+1]` from
    /// `w[..=t]`, or the given `targets`, `seqs × ctx`, where
    /// `IGNORE_TARGET` predicts nothing), adding the gradient of their
    /// summed objective times `scale` into `grads`. Returns the summed loss
    /// (synchronizes).
    ///
    /// # Safety
    /// `params` and `grads` must address live FP32 device buffers of the
    /// layout's total length on the engine's stream.
    pub unsafe fn gradient(&self, params: u64, grads: u64, windows: &[Vec<u32>], targets: Option<&[u32]>, scale: f64, weights: Objective) -> Result<Loss, GpuError> {
        let (distinct, count) = self.load(windows, targets)?;
        let c = Ctx { dev: &self.dev, layout: &self.layout, x: self.x, params, grads, meta: &self.meta, recur: &self.recur };
        self.forward(&c, None)?;
        self.objective(true, scale, weights)?;
        self.backward(&c, distinct)?;
        self.loss_sum(count)
    }

    /// The summed loss of `windows` and `targets` as in
    /// [`BackboneEngine::gradient`], without gradients.
    ///
    /// # Safety
    /// `params` must address a live FP32 device buffer of the layout's total
    /// length on the engine's stream.
    pub unsafe fn loss(&self, params: u64, windows: &[Vec<u32>], targets: Option<&[u32]>, scale: f64, weights: Objective) -> Result<Loss, GpuError> {
        let (_, count) = self.load(windows, targets)?;
        self.forward(&Ctx { dev: &self.dev, layout: &self.layout, x: self.x, params, grads: 0, meta: &self.meta, recur: &self.recur }, None)?;
        self.objective(false, scale, weights)?;
        self.loss_sum(count)
    }

    fn objective(&self, grad: bool, scale: f64, weights: Objective) -> Result<(), GpuError> {
        let (x, b) = (self.x, &self.batch);
        let args = [A::P(b.logits.ptr), A::P(b.lambda.ptr), A::P(b.target.ptr), int(x.rows), int(x.vocab), int(self.outer.len()), A::F(scale as f32), A::F(weights.entropy as f32), A::F(weights.deep_supervision as f32), A::I(i32::from(grad)), A::P(b.dlambda.ptr), A::P(b.loss.ptr)];
        self.dev.rows("objective", x.rows, &args)
    }

    fn loss_sum(&self, count: usize) -> Result<Loss, GpuError> {
        let host = self.dev.stream.clone_dtoh(&self.batch.loss._slice).map_err(err)?;
        let rows = host.as_chunks::<2>().0;
        let value = rows.iter().map(|v| f64::from(v[0])).sum();
        let nll = rows.iter().map(|v| f64::from(v[1])).sum();
        Ok(Loss { value, nll, count })
    }

    /// The forward pass; with `halt`, under its exit rule.
    pub(super) fn forward(&self, c: &Ctx<'_>, halt: Option<&Halt>) -> Result<(), GpuError> {
        let (dev, x, b, l) = (c.dev, self.x, &self.batch, &self.layout);
        let (n, d) = (x.rows * x.d, x.d);
        dev.each("gather_rows", n, &[A::P(c.at(l.tok)), A::P(b.tok.ptr), long(n), int(d), A::P(b.raw.ptr)])?;
        dev.warp_rows("norm_forward", x.rows, &[A::P(b.raw.ptr), A::P(0), int(d), A::I(1), A::P(b.x0.y.ptr), A::P(b.x0.inv.ptr)])?;
        dev.copy(self.prelude.sources[0].v.ptr, b.x0.y.ptr, n)?;
        stack::forward(c, &self.prelude, None)?;
        let freeze = |j: usize, app: usize| halt.filter(|_| j > 0).map(|h| Freeze { exit: h.exit.ptr, step: j, held: &h.held[app] });
        let e = self.prelude.out.ptr;
        let (mut y, mut z) = (b.zero.ptr, b.zero.ptr);
        let mut core = self.core.iter();
        for (j, o) in self.outer.iter().enumerate() {
            for app in 0..l.config.recursion.inner {
                let tape = core.next().expect("core tapes");
                dev.each("add3", n, &[A::P(z), A::P(y), A::P(e), long(n), A::P(tape.sources[0].v.ptr)])?;
                stack::forward(c, tape, freeze(j, app))?;
                z = tape.out.ptr;
            }
            let tape = core.next().expect("core tapes");
            dev.each("add3", n, &[A::P(y), A::P(z), A::P(0), long(n), A::P(tape.sources[0].v.ptr)])?;
            stack::forward(c, tape, freeze(j, l.config.recursion.inner))?;
            y = tape.out.ptr;
            dev.copy(o.coda.sources[0].v.ptr, y, n)?;
            stack::forward(c, &o.coda, freeze(j, l.config.recursion.inner + 1))?;
            dev.warp_rows("norm_forward", x.rows, &[A::P(o.coda.out.ptr), A::P(c.at(l.head_norm)), int(d), A::I(1), A::P(o.head.y.ptr), A::P(o.head.inv.ptr)])?;
            dev.warp_rows("norm_forward", x.rows, &[A::P(y), A::P(0), int(d), A::I(1), A::P(o.yk.y.ptr), A::P(o.yk.inv.ptr)])?;
            dev.rows("halt_forward", x.rows, &[A::P(o.yk.y.ptr), A::P(c.at(l.halt_w)), A::P(c.at(l.halt_b)), int(d), A::P(b.lambda.at(j * x.rows))])?;
            if let Some(h) = halt {
                dev.each("halt_update", x.rows, &[A::P(b.lambda.ptr), A::P(h.exit.ptr), int(x.rows), int(j), int(self.outer.len()), A::F(h.threshold)])?;
            }
            dev.mm_dx((x.rows, x.vocab, d), o.head.y.ptr, c.at(l.tok), b.logits.at(j * x.rows * x.vocab), false)?;
        }
        Ok(())
    }

    fn backward(&self, c: &Ctx<'_>, distinct: usize) -> Result<(), GpuError> {
        let (dev, x, b, k, l) = (c.dev, self.x, &self.batch, &self.back, &self.layout);
        let (n, d, rows, s) = (x.rows * x.d, x.d, x.rows, &self.scratch);
        let inner = l.config.recursion.inner;
        for buf in [&k.dy, &k.dz, &k.de] {
            dev.zero(buf.ptr, n)?;
        }
        for (j, o) in self.outer.iter().enumerate().rev() {
            let dl = b.logits.at(j * rows * x.vocab);
            dev.mm((rows, x.vocab, d), dl, c.at(l.tok), k.dhn.ptr, false)?;
            dev.mm_dw((rows, x.vocab, d), dl, o.head.y.ptr, c.grad(l.tok))?;
            let args = [A::P(k.dhn.ptr), A::P(o.coda.out.ptr), A::P(o.head.inv.ptr), A::P(c.at(l.head_norm)), int(d), A::I(1), A::I(0), A::P(k.dc.ptr), A::P(s.contrib.ptr)];
            dev.warp_rows("norm_backward", rows, &args)?;
            dev.colsum(rows, d, s.contrib.ptr, c.grad(l.head_norm), None)?;
            let din = stack::backward(c, &o.coda, k.dc.ptr, s)?;
            dev.copy(k.dyj.ptr, din, n)?;
            let y_tape = &self.core[j * (inner + 1) + inner];
            dev.each("halt_backward", n, &[A::P(b.dlambda.at(j * rows)), A::P(b.lambda.at(j * rows)), A::P(c.at(l.halt_w)), int(rows), int(d), A::P(k.dzh.ptr), A::P(k.dyk.ptr)])?;
            dev.colsum(rows, 1, k.dzh.ptr, c.grad(l.halt_b), None)?;
            dev.colsum(rows, d, o.yk.y.ptr, c.grad(l.halt_w), Some(k.dzh.ptr))?;
            let args = [A::P(k.dyk.ptr), A::P(y_tape.out.ptr), A::P(o.yk.inv.ptr), A::P(0), int(d), A::I(1), A::I(1), A::P(k.dyj.ptr), A::P(0)];
            dev.warp_rows("norm_backward", rows, &args)?;
            dev.each("add_into", n, &[A::P(k.dy.ptr), A::P(k.dyj.ptr), long(n)])?;
            let din = stack::backward(c, y_tape, k.dy.ptr, s)?;
            dev.copy(k.dy.ptr, din, n)?;
            dev.each("add_into", n, &[A::P(k.dz.ptr), A::P(din), long(n)])?;
            for tape in self.core[j * (inner + 1)..j * (inner + 1) + inner].iter().rev() {
                let din = stack::backward(c, tape, k.dz.ptr, s)?;
                dev.copy(k.dz.ptr, din, n)?;
                dev.each("add_into", n, &[A::P(k.dy.ptr), A::P(din), long(n)])?;
                dev.each("add_into", n, &[A::P(k.de.ptr), A::P(din), long(n)])?;
            }
        }
        let dx0 = stack::backward(c, &self.prelude, k.de.ptr, s)?;
        dev.warp_rows("norm_backward", rows, &[A::P(dx0), A::P(b.raw.ptr), A::P(b.x0.inv.ptr), A::P(0), int(d), A::I(1), A::I(0), A::P(k.dc.ptr), A::P(0)])?;
        dev.each("scatter_rows", distinct * d, &[A::P(k.dc.ptr), A::P(b.order.ptr), A::P(b.start.ptr), A::P(b.ids.ptr), int(distinct), int(d), A::P(c.grad(l.tok))])
    }
}
