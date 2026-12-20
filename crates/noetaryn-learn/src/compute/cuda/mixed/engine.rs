// SPDX-License-Identifier: Apache-2.0
//! The mixed-precision engine: construction, kernel launches, products and
//! transfers.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use cudarc::driver::{result as drv, CudaContext, CudaFunction, CudaStream, LaunchConfig, ValidAsZeroBits};

use super::*;
use crate::model::Layout;
use crate::training::TrainState;

/// Kernel sources and the kernels each defines.
const SOURCES: [(&str, &[&str]); 2] = [
    (include_str!("rows.cu"), &["embed", "ln_fwd", "ln_bwd", "ln_param_partial", "sum_chunks", "add_into", "xent", "embed_bwd"]),
    (include_str!("update.cu"), &["sumsq_partial", "norm_clip", "adamw", "mirror"]),
];
/// The BF16 token embedding is padded to a multiple of this many rows, so
/// logits rows stay aligned for the tensor cores.
const VOCAB_ALIGN: usize = 64;
/// Bytes of one chunk of FP32 logits and their BF16 gradient.
const LOGIT_BYTES: usize = 256 << 20;
/// Rows per block of the warp-per-row kernels.
const WARP_ROWS: u32 = 8;
/// Share of the device's total memory the engine plans to use. The
/// micro-batch follows from it and the model alone, never from memory that
/// happens to be free, so a run and its resumption split batches alike.
const MEMORY_SHARE: f64 = 0.6;
/// Share of the device's total memory for evaluation during training, which
/// reads the master weights in place.
const VALIDATION_SHARE: f64 = 0.1;

/// The largest divisor of `batch` whose micro-batches fit the memory plan of
/// a device with `total` bytes (at least 1).
fn micro_batch(layout: &Layout, batch: usize, vp: usize, total: usize) -> usize {
    let c = layout.config;
    let fixed = 19 * layout.total + 2 * (vp - c.vocab) * c.d_model + LOGIT_BYTES + (64 << 20);
    let budget = (total as f64 * MEMORY_SHARE) as usize;
    let fits = |m: usize| fixed + m * bytes_per_sequence(layout) <= budget;
    (1..=batch).rev().find(|&m| batch.is_multiple_of(m) && fits(m)).unwrap_or(1)
}

/// Weights, optimizer state and activations of the mixed-precision step for
/// a fixed batch, resident on one CUDA device. FP32 master weights and
/// moments; BF16 tensor-core products with FP32 accumulation; FP32 residual
/// stream and reductions.
pub struct MixedEngine {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) lt: Lt,
    pub(super) attention: Attention,
    pub(super) kernels: HashMap<&'static str, CudaFunction>,
    pub(super) layout: Layout,
    pub(super) batch: usize,
    /// Sequences per micro-batch; gradients of micro-batches accumulate in order.
    pub(super) micro: usize,
    /// Explicit slots are staged for packed dialogue rows. Trace isolation
    /// also uses holes, but derives its slots from model semantics.
    pub(super) explicit_slots: bool,
    pub(super) has_holes: bool,
    /// Padded vocabulary of the logits.
    pub(super) vp: usize,
    /// Rows per logits chunk.
    pub(super) chunk: usize,
    pub(super) w: Weights,
    pub(super) a: Activations,
    /// Addressed by the step graph, which the stepper drops first.
    pub(super) host: HostBatch,
    pub(super) engine_bytes: u64,
}

impl fmt::Debug for MixedEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MixedEngine").field("batch", &self.batch).field("micro", &self.micro).field("engine_bytes", &self.engine_bytes).finish_non_exhaustive()
    }
}

impl MixedEngine {
    /// Compiles the kernels, uploads `state` and allocates every buffer for
    /// `batch` sequences of the model context on device `ordinal`, split into
    /// the largest micro-batches the device's memory plan holds.
    pub fn new(layout: &Layout, batch: usize, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        Self::build(layout, (batch, None), state, ordinal)
    }

    /// As [`MixedEngine::new`], with micro-batches of `micro` sequences when given.
    pub fn build(layout: &Layout, (batch, micro): (usize, Option<usize>), state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        Self::build_with_slots(layout, (batch, micro), state, ordinal, false)
    }

    pub fn build_with_slots(layout: &Layout, (batch, micro): (usize, Option<usize>), state: &TrainState, ordinal: usize, explicit_slots: bool) -> Result<Self, GpuError> {
        libraries_present()?;
        let c = layout.config;
        if batch == 0 || state.params.len() != layout.total || layout.tok() != 0 {
            return Err(GpuError("batch must be positive and the state must match the layout".into()));
        }
        if !c.d_ff.is_multiple_of(8) {
            return Err(GpuError(format!("the mixed-precision engine needs d_ff divisible by 8, got {}", c.d_ff)));
        }
        if explicit_slots && !c.steps.is_shared() {
            return Err(GpuError("packed dialogue requires shared trace steps".into()));
        }
        let has_holes = explicit_slots || !c.steps.is_shared();
        let ctx = CudaContext::new(ordinal).map_err(err)?;
        // SAFETY: the engine uses one stream only.
        unsafe { ctx.disable_event_tracking() };
        // A stream of its own (not the legacy default stream), so a step can be captured as a graph.
        let stream = ctx.new_stream().map_err(err)?;
        let attention = Attention::new(stream.clone(), c.head_dim(), has_holes)?;
        let kernels = compile(&ctx, &SOURCES, &[])?;
        // Measured algorithms, kept in the algorithm table: the step runs the
        // fastest products and stays reproducible across processes.
        let lt = Lt::measured(stream.clone(), table_dir().as_deref())?;
        let vp = c.vocab.next_multiple_of(VOCAB_ALIGN);
        let micro = match micro {
            Some(m) if m > 0 && batch % m == 0 => m,
            Some(m) => return Err(GpuError(format!("micro-batch {m} does not divide batch {batch}"))),
            None => micro_batch(layout, batch, vp, ctx.mem_get_info().map_err(err)?.1),
        };
        let n = micro * c.ctx;
        let chunk = n.min((LOGIT_BYTES / (6 * vp)).max(64) / 64 * 64);
        let mut alloc = Alloc::new(&stream);
        let w = Weights::upload(&mut alloc, layout, state, vp)?;
        let a = Activations::new(&mut alloc, layout, (batch, micro), chunk, vp, has_holes)?;
        let engine_bytes = alloc.bytes;
        let host = HostBatch::new(&ctx, layout, (batch, micro), has_holes)?;
        let layout = layout.clone();
        let engine = Self { ctx, stream, lt, attention, kernels, layout, batch, micro, explicit_slots, has_holes, vp, chunk, w, a, host, engine_bytes };
        let (split, shift) = engine.mirror_shift();
        let total = engine.layout.total;
        engine.launch("mirror", grid(total), &[A::P(engine.w.p16.ptr), A::P(engine.w.p.ptr), long(total), long(split), long(shift)])?;
        engine.stream.synchronize().map_err(err)?;
        Ok(engine)
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Sequences per micro-batch.
    pub fn micro_batch(&self) -> usize {
        self.micro
    }

    /// FP32 evaluation of the master weights in place, on the engine's stream.
    pub(super) fn scorer(&self, sequences: Option<usize>) -> Result<InferEngine, GpuError> {
        // SAFETY: the master weights stay allocated while the engine lives
        // (the stepper drops the scorer first) and change only on its stream.
        unsafe { InferEngine::sharing(self.stream.clone(), &self.layout, self.w.p.ptr, VALIDATION_SHARE, sequences) }
    }

    pub fn memory(&self) -> Result<DeviceMemory, GpuError> {
        let (free, total) = self.ctx.mem_get_info().map_err(err)?;
        Ok(DeviceMemory { engine_bytes: self.engine_bytes, device_free_bytes: free as u64, device_total_bytes: total as u64 })
    }

    /// Positions of a micro-batch: sequences × context.
    pub(super) fn rows(&self) -> usize {
        self.micro * self.layout.config.ctx
    }

    /// (Master elements kept in place, offset of every later one) in the BF16 mirror.
    pub(super) fn mirror_shift(&self) -> (usize, usize) {
        let c = self.layout.config;
        (c.vocab * c.d_model, (self.vp - c.vocab) * c.d_model)
    }

    /// Address in the BF16 mirror of master offset `off`.
    pub(super) fn w16(&self, off: usize) -> u64 {
        let (split, shift) = self.mirror_shift();
        self.w.p16.at(if off < split { off } else { off + shift })
    }

    /// One warp per row, `WARP_ROWS` rows per block.
    pub(super) fn warps(rows: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (rows.div_ceil(WARP_ROWS as usize) as u32, 1, 1), block_dim: (32 * WARP_ROWS, 1, 1), shared_mem_bytes: 0 }
    }

    /// Queues kernel `name`; each call site passes exactly its parameter
    /// list, and every pointer addresses a live engine buffer large enough
    /// for the launch geometry.
    pub(super) fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
        launch(&self.stream, &self.kernels[name], cfg, args)
    }

    /// Issues a product whose operands are engine buffers.
    pub(super) fn mm(&self, g: Gemm, ops: Operands) -> Result<(), GpuError> {
        // SAFETY: every call site passes addresses inside live engine buffers
        // sized for the product's shape (weights at layout offsets, saved
        // activations at layer offsets); offsets keep 16-byte alignment
        // because d_model is a multiple of 16 and d_ff of 8.
        unsafe { self.lt.run(g, ops) }
    }

    /// Sequences, positions and heads of the step's attention.
    pub(super) fn attention_shape(&self) -> Shape {
        Shape { batch: self.micro, ctx: self.layout.config.ctx, heads: self.layout.config.n_head }
    }

    /// Queues the copy of page-locked `host` into the device buffer `dst`.
    pub(super) fn copy_in<T: ValidAsZeroBits>(&self, dst: &Buf<T>, host: &Pinned<T>) -> Result<(), GpuError> {
        // SAFETY: every host-batch buffer is no longer than its device
        // buffer; the host batch outlives the queued copy and any graph.
        unsafe { drv::memcpy_htod_async(dst.ptr, host.slice(), self.stream.cu_stream()) }.map_err(err)
    }

    /// Queues the copy of the device buffer `src` into page-locked `host`.
    pub(super) fn copy_out<T: ValidAsZeroBits>(stream: &CudaStream, host: &mut Pinned<T>, src: &Buf<T>) -> Result<(), GpuError> {
        // SAFETY: as for `copy_in`; the host reads `host` only after the
        // stream is synchronized.
        unsafe { drv::memcpy_dtoh_async(host.slice_mut(), src.ptr, stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        // SAFETY: `ptr..ptr + bytes` lies inside a live engine buffer.
        unsafe { drv::memset_d8_async(ptr, 0, bytes, self.stream.cu_stream()) }.map_err(err)
    }

    pub(super) fn download<T>(&self, src: u64, out: &mut [T]) -> Result<(), GpuError> {
        // SAFETY: `src` addresses at least `out.len()` elements of `T`; the
        // stream is synchronized before `out` is read.
        unsafe { drv::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }.map_err(err)?;
        self.stream.synchronize().map_err(err)
    }
}
