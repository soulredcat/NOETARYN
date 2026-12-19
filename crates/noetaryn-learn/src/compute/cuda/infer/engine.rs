// SPDX-License-Identifier: Apache-2.0
//! The inference engine: weights, buffers sized by a memory plan, the
//! forward pass of a batch of sequences through the key-value cache, and
//! the per-row likelihoods it yields.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use cudarc::driver::{result as drv, CudaContext, CudaFunction, CudaStream, DeviceRepr, LaunchConfig, ValidAsZeroBits};

use super::*;
use crate::model::{Layout, Slot};

const SOURCES: [(&str, &[&str]); 2] = [
    (include_str!("rows.cu"), &["embed", "layernorm", "kv_store", "gather", "nll", "argmax"]),
    (include_str!("attend.cu"), &["attend"]),
];
/// Bytes of one chunk of logits.
const LOGIT_BYTES: usize = 64 << 20;
/// Most sequences in one pass.
const MAX_SEQS: usize = 4096;
/// Rows per block of the warp-per-row LayerNorm.
const WARP_ROWS: usize = 8;
/// Queries and threads per attention block (attend.cu).
const QUERY_TILE: usize = 16;
const ATTEND_THREADS: u32 = 128;

/// Device buffers of one pass of `seqs` sequences of up to `ctx` rows.
pub(super) struct Buffers {
    pub(super) x: Buf<f32>,
    xmid: Buf<f32>,
    pub(super) ln: Buf<f32>,
    qkv: Buf<f32>,
    pub(super) y: Buf<f32>,
    h: Buf<f32>,
    /// Keys and values: [layer][slot][head][ctx][head_dim].
    kc: Buf<f32>,
    vc: Buf<f32>,
    pub(super) logits: Buf<f32>,
    nll: Buf<f64>,
    ids: Buf<u32>,
    targets: Buf<i32>,
    slot: Buf<u32>,
    pos0: Buf<u32>,
    /// Embedding position and attention hole of each row (model/steps.rs).
    pos: Buf<u32>,
    holes: Buf<u32>,
    pub(super) rows: Buf<u32>,
    pub(super) next: Buf<u32>,
}

/// The model's FP32 weights and the buffers of batched inference, resident
/// on one CUDA device.
pub struct InferEngine {
    stream: Arc<CudaStream>,
    lt: Lt,
    kernels: HashMap<&'static str, CudaFunction>,
    pub(super) layout: Layout,
    /// Device address of the weights, in the layout's order.
    params: u64,
    /// The weights, when the engine holds its own copy.
    _owned: Option<Buf<f32>>,
    /// Sequences per pass.
    pub(super) seqs: usize,
    /// Row stride of logits (the vocabulary, rounded up to 16 bytes) and rows per logits chunk.
    pub(super) ldv: usize,
    chunk: usize,
    pub(super) b: Buffers,
}

impl fmt::Debug for InferEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferEngine").field("seqs", &self.seqs).finish_non_exhaustive()
    }
}

/// Bytes per sequence of a pass: activations, inputs and likelihoods per
/// position, and the key-value cache of every layer.
fn bytes_per_sequence(layout: &Layout) -> usize {
    let c = layout.config;
    c.ctx * (28 * c.d_model + 4 * c.d_ff + 16 + 8 * c.n_layer * c.d_model)
}

/// Share of the device's memory a registered evaluation plans to use. The
/// independent evaluator and every candidate-side check use this one plan,
/// so both score with the same batches, and it leaves room for the other
/// users of a shared development device.
pub const EVALUATION_SHARE: f64 = 0.25;

/// Sequences per pass that fit `share` of `device_bytes` beside `weights`
/// bytes of weights. Follows from the model and the device alone, never from
/// momentarily free memory.
fn sequences(layout: &Layout, device_bytes: usize, share: f64, weights: usize) -> usize {
    let budget = (device_bytes as f64 * share) as usize;
    (budget.saturating_sub(weights + LOGIT_BYTES + (64 << 20)) / bytes_per_sequence(layout)).clamp(1, MAX_SEQS)
}

impl InferEngine {
    /// Copies `params` to device `ordinal` and sizes passes to `share` of the device's memory.
    pub fn new(layout: &Layout, params: &[f32], ordinal: usize, share: f64) -> Result<Self, GpuError> {
        Self::planned(layout, params, ordinal, |(_, total)| sequences(layout, total, share, 4 * layout.total))
    }

    /// Development diagnostics share the device with unrelated jobs. After
    /// uploading weights, leave one fifth of the remaining memory free and
    /// allocate no more cache slots than the caller can fill. Registered
    /// evaluations retain their fixed batch plan.
    pub fn for_prompts(layout: &Layout, params: &[f32], ordinal: usize, count: usize) -> Result<Self, GpuError> {
        Self::planned(layout, params, ordinal, |(free, _)| {
            let budget = free - free / 5;
            let fixed = LOGIT_BYTES + (64 << 20);
            let slots = budget.saturating_sub(fixed) / (bytes_per_sequence(layout) + 16);
            slots.min(MAX_SEQS).min(count)
        })
    }

    /// An engine over FP32 weights already on the device (a training
    /// engine's master weights at `params`), on `stream`, with passes sized
    /// to `share` of the device's memory.
    ///
    /// # Safety
    /// `params` must hold the layout's weights on `stream`'s device and stay
    /// allocated while the engine lives; work that changes them must run on
    /// `stream`.
    pub(crate) unsafe fn sharing(stream: Arc<CudaStream>, layout: &Layout, params: u64, share: f64, pinned: Option<usize>) -> Result<Self, GpuError> {
        let ctx = stream.context().clone();
        let seqs = match pinned {
            Some(n) if (1..=MAX_SEQS).contains(&n) => n,
            Some(_) => return Err(GpuError("invalid pinned validation sequence count".into())),
            None => sequences(layout, ctx.mem_get_info().map_err(err)?.1, share, 0),
        };
        Self::build(ctx, stream, layout, (params, None), seqs)
    }

    /// As [`InferEngine::new`], with `seqs((free, total))` sequences per pass.
    pub(super) fn planned(layout: &Layout, params: &[f32], ordinal: usize, seqs: impl FnOnce((usize, usize)) -> usize) -> Result<Self, GpuError> {
        libraries_present()?;
        if params.len() != layout.total {
            return Err(GpuError(format!("{} weights for a layout of {}", params.len(), layout.total)));
        }
        let ctx = CudaContext::new(ordinal).map_err(err)?;
        // SAFETY: the engine uses one stream only.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err)?;
        let owned = Buf::new(stream.clone_htod(params).map_err(err)?, &stream);
        let seqs = seqs(ctx.mem_get_info().map_err(err)?);
        if seqs == 0 {
            return Err(GpuError("no prompt fits the available device memory".into()));
        }
        Self::build(ctx, stream, layout, (owned.ptr, Some(owned)), seqs)
    }

    /// An engine for `seqs` sequences per pass over the weights at device
    /// address `params` (or `owned`), on `stream`.
    pub(super) fn build(ctx: Arc<CudaContext>, stream: Arc<CudaStream>, layout: &Layout, (params, owned): (u64, Option<Buf<f32>>), seqs: usize) -> Result<Self, GpuError> {
        let c = layout.config;
        let hd = c.head_dim();
        if !c.d_model.is_multiple_of(4) || !c.d_ff.is_multiple_of(4) || hd > 128 {
            return Err(GpuError(format!("GPU evaluation needs d_model and d_ff divisible by 4 and a head dimension of at most 128, got {c:?}")));
        }
        let holes = !c.steps.is_shared();
        let kernels = compile(&ctx, &SOURCES, &[format!("-DHD={hd}"), format!("-DHOLES={}", u8::from(holes))])?;
        let lt = Lt::new(stream.clone())?;
        let ldv = c.vocab.next_multiple_of(4);
        let chunk = (LOGIT_BYTES / (4 * ldv)).max(1);
        let (n, d) = (seqs * c.ctx, c.d_model);
        let cache = c.n_layer * n * d;
        let zeros = |len: usize| -> Result<Buf<f32>, GpuError> { Ok(Buf::new(stream.alloc_zeros::<f32>(len.max(1)).map_err(err)?, &stream)) };
        let b = Buffers {
            x: zeros(n * d)?,
            xmid: zeros(n * d)?,
            ln: zeros(n * d)?,
            qkv: zeros(3 * n * d)?,
            y: zeros(n * d)?,
            h: zeros(n * c.d_ff)?,
            kc: zeros(cache)?,
            vc: zeros(cache)?,
            logits: zeros(chunk * ldv)?,
            nll: alloc(&stream, n)?,
            ids: alloc(&stream, n)?,
            targets: alloc(&stream, n)?,
            slot: alloc(&stream, seqs)?,
            pos0: alloc(&stream, seqs)?,
            pos: alloc(&stream, n)?,
            holes: alloc(&stream, if holes { 2 * n } else { 0 })?,
            rows: alloc(&stream, seqs)?,
            next: alloc(&stream, seqs)?,
        };
        Ok(Self { stream, lt, kernels, layout: layout.clone(), params, _owned: owned, seqs, ldv, chunk, b })
    }

    pub(super) fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
        launch(&self.stream, &self.kernels[name], cfg, args)
    }

    fn mm(&self, g: Gemm, ops: Operands) -> Result<(), GpuError> {
        // SAFETY: every call site passes weights at layout offsets (16-byte
        // aligned: d_model and d_ff are multiples of 4) and engine buffers
        // sized for `seqs` sequences of `ctx` rows, at the product's shape.
        unsafe { self.lt.run(g, ops) }
    }

    /// Device address of the weight at layout offset `off`.
    fn w(&self, off: usize) -> u64 {
        self.params + 4 * off as u64
    }

    pub(super) fn layernorm(&self, y: u64, x: u64, gain: usize, rows: usize) -> Result<(), GpuError> {
        let cfg = LaunchConfig { grid_dim: (rows.div_ceil(WARP_ROWS) as u32, 1, 1), block_dim: (32 * WARP_ROWS as u32, 1, 1), shared_mem_bytes: 0 };
        let d = self.layout.config.d_model;
        self.launch("layernorm", cfg, &[A::P(y), A::P(x), A::P(self.w(gain)), A::P(self.w(gain + d)), int(d), int(rows)])
    }

    /// Runs `ids.len() / nq` sequences of `nq` rows through every block:
    /// sequence s holds `ids[s * nq..][..nq]` at cache positions `pos0[s]..`
    /// and keeps its keys and values in cache slot `slot[s]`; row r adds the
    /// embedding of position `at[r].pos` and skips the keys of `at[r].hole`.
    pub(super) fn pass(&self, ids: &[u32], slot: &[u32], pos0: &[u32], nq: usize, at: &[Slot]) -> Result<(), GpuError> {
        let (lay, b) = (&self.layout, &self.b);
        let c = lay.config;
        let (n, d, ff, rows) = (slot.len(), c.d_model, c.d_ff, ids.len());
        assert!(n <= self.seqs && rows == n * nq && pos0.len() == n && at.len() == rows && nq > 0, "pass outside the engine's plan");
        self.upload(&b.ids, ids)?;
        self.upload(&b.slot, slot)?;
        self.upload(&b.pos0, pos0)?;
        self.upload(&b.pos, &at.iter().map(|s| s.pos).collect::<Vec<_>>())?;
        if !c.steps.is_shared() {
            self.upload(&b.holes, &at.iter().flat_map(|s| s.hole).collect::<Vec<_>>())?;
        }
        self.launch("embed", per_row(rows), &[A::P(b.x.ptr), A::P(self.w(lay.tok())), A::P(self.w(lay.pos())), A::P(b.ids.ptr), A::P(b.pos.ptr), int(d)])?;
        let fp32 = |m: usize, n: usize, k: usize| Gemm { input: Elem::F32, epilogue: Epilogue::Bias, ..Gemm::new(m, n, k, false, false) };
        let scale = 1.0 / (c.head_dim() as f32).sqrt();
        let attend = LaunchConfig { grid_dim: (nq.div_ceil(QUERY_TILE) as u32, c.n_head as u32, n as u32), block_dim: (ATTEND_THREADS, 1, 1), shared_mem_bytes: 0 };
        for (l, o) in lay.layers().iter().enumerate() {
            let (kc, vc) = (b.kc.at(l * self.seqs * c.ctx * d), b.vc.at(l * self.seqs * c.ctx * d));
            let cache = [A::P(kc), A::P(vc)];
            let seqs = [A::P(b.slot.ptr), A::P(b.pos0.ptr), int(nq), int(c.ctx), int(c.n_head)];
            self.layernorm(b.ln.ptr, b.x.ptr, o.ln1_g, rows)?;
            self.mm(fp32(rows, 3 * d, d), Operands { a: b.ln.ptr, b: self.w(o.w_qkv), d: b.qkv.ptr, bias: self.w(o.b_qkv), ..Default::default() })?;
            self.launch("kv_store", per_row(rows), &[cache[0], cache[1], A::P(b.qkv.ptr), seqs[0], seqs[1], seqs[2], seqs[3], seqs[4], int(c.head_dim())])?;
            self.launch("attend", attend, &[A::P(b.y.ptr), A::P(b.qkv.ptr), cache[0], cache[1], seqs[0], seqs[1], seqs[2], seqs[3], seqs[4], A::P(b.holes.ptr), A::F(scale)])?;
            let ops = Operands { a: b.y.ptr, b: self.w(o.w_o), c: b.x.ptr, d: b.xmid.ptr, bias: self.w(o.b_o), aux: 0 };
            self.mm(Gemm { accumulate: true, ..fp32(rows, d, d) }, ops)?;
            self.layernorm(b.ln.ptr, b.xmid.ptr, o.ln2_g, rows)?;
            let ops = Operands { a: b.ln.ptr, b: self.w(o.w_fc), d: b.h.ptr, bias: self.w(o.b_fc), ..Default::default() };
            self.mm(Gemm { epilogue: Epilogue::GeluBias, ..fp32(rows, ff, d) }, ops)?;
            let ops = Operands { a: b.h.ptr, b: self.w(o.w_proj), c: b.xmid.ptr, d: b.x.ptr, bias: self.w(o.b_proj), aux: 0 };
            self.mm(Gemm { accumulate: true, ..fp32(rows, d, ff) }, ops)?;
        }
        Ok(())
    }

    /// Logits of the `rows` final-LayerNorm rows at `ln`, a chunk at a time,
    /// each chunk handed to `per_chunk(first row, rows)`.
    pub(super) fn logits(&self, ln: u64, rows: usize, mut per_chunk: impl FnMut(usize, usize) -> Result<(), GpuError>) -> Result<(), GpuError> {
        let c = self.layout.config;
        for r0 in (0..rows).step_by(self.chunk) {
            let r = self.chunk.min(rows - r0);
            let g = Gemm { input: Elem::F32, ldd: self.ldv, ..Gemm::new(r, c.vocab, c.d_model, false, true) };
            self.mm(g, Operands { a: ln + 4 * (r0 * c.d_model) as u64, b: self.w(self.layout.tok()), d: self.b.logits.ptr, ..Default::default() })?;
            per_chunk(r0, r)?;
        }
        Ok(())
    }

    /// After [`InferEngine::pass`]: the NLL (nats) of each of its rows
    /// against `targets` (negative: not scored, NLL 0).
    pub(super) fn nll(&self, targets: &[i32]) -> Result<Vec<f64>, GpuError> {
        let (b, rows, c) = (&self.b, targets.len(), self.layout.config);
        self.upload(&b.targets, targets)?;
        self.layernorm(b.ln.ptr, b.x.ptr, self.layout.lnf_g(), rows)?;
        self.logits(b.ln.ptr, rows, |r0, r| {
            let (out, t) = (b.nll.ptr + 8 * r0 as u64, b.targets.ptr + 4 * r0 as u64);
            self.launch("nll", per_row(r), &[A::P(out), A::P(b.logits.ptr), A::P(t), int(c.vocab), int(self.ldv)])
        })?;
        self.download(&b.nll, rows)
    }

    pub(super) fn upload<T: DeviceRepr>(&self, buf: &Buf<T>, host: &[T]) -> Result<(), GpuError> {
        // SAFETY: every buffer holds a full pass; `host` is pageable memory,
        // copied out before the call returns.
        unsafe { drv::memcpy_htod_async(buf.ptr, host, self.stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn download<T: DeviceRepr + Default + Copy>(&self, buf: &Buf<T>, len: usize) -> Result<Vec<T>, GpuError> {
        let mut out = vec![T::default(); len];
        // SAFETY: `buf` holds at least `len` elements; the stream is
        // synchronized before `out` is read.
        unsafe { drv::memcpy_dtoh_async(&mut out, buf.ptr, self.stream.cu_stream()) }.map_err(err)?;
        self.stream.synchronize().map_err(err)?;
        Ok(out)
    }
}

/// A zeroed device buffer of `len` elements on `stream`.
fn alloc<T: DeviceRepr + ValidAsZeroBits>(stream: &Arc<CudaStream>, len: usize) -> Result<Buf<T>, GpuError> {
    Ok(Buf::new(stream.alloc_zeros::<T>(len.max(1)).map_err(err)?, stream))
}
