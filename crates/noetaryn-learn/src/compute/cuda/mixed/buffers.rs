// SPDX-License-Identifier: Apache-2.0
//! Device buffers of the mixed-precision step: weights and optimizer state,
//! saved activations, per-step scratch, and the host side of a batch.

use std::mem::size_of;
use std::sync::Arc;

use cudarc::driver::{result as drv, CudaContext, CudaStream, DeviceRepr, ValidAsZeroBits};

use super::*;
use crate::model::Layout;
use crate::training::TrainState;

/// Allocates zeroed device buffers on one stream and counts their bytes.
pub(super) struct Alloc<'a> {
    stream: &'a Arc<CudaStream>,
    pub(super) bytes: u64,
}

impl<'a> Alloc<'a> {
    pub(super) fn new(stream: &'a Arc<CudaStream>) -> Self {
        Self { stream, bytes: 0 }
    }

    pub(super) fn zeros<T: DeviceRepr + ValidAsZeroBits>(&mut self, len: usize) -> Result<Buf<T>, GpuError> {
        self.bytes += (size_of::<T>() * len.max(1)) as u64;
        Ok(Buf::new(self.stream.alloc_zeros::<T>(len.max(1)).map_err(err)?, self.stream))
    }

    fn upload<T: DeviceRepr>(&mut self, host: &[T]) -> Result<Buf<T>, GpuError> {
        self.bytes += std::mem::size_of_val(host) as u64;
        Ok(Buf::new(self.stream.clone_htod(host).map_err(err)?, self.stream))
    }
}

/// FP32 master weights, gradient, AdamW moments and decay mask in the
/// layout's flat order, and the BF16 mirror the products read. The mirror
/// pads the token embedding (first in the layout) to `vp` zero-filled rows;
/// every later tensor sits `(vp - vocab) · d` elements further on.
pub(super) struct Weights {
    pub(super) p: Buf<f32>,
    pub(super) g: Buf<f32>,
    pub(super) m: Buf<f32>,
    pub(super) v: Buf<f32>,
    pub(super) mask: Buf<u8>,
    pub(super) p16: Buf<u16>,
}

impl Weights {
    pub(super) fn upload(alloc: &mut Alloc, layout: &Layout, state: &TrainState, vp: usize) -> Result<Self, GpuError> {
        let c = layout.config;
        Ok(Self {
            p: alloc.upload(&state.params)?,
            g: alloc.zeros(layout.total)?,
            m: alloc.upload(&state.m)?,
            v: alloc.upload(&state.v)?,
            mask: alloc.upload(&layout.decay_mask())?,
            p16: alloc.zeros(layout.total + (vp - c.vocab) * c.d_model)?,
        })
    }
}

/// Activations saved for the backward pass (every layer) and per-step
/// scratch. `x` and `xmid` are the FP32 residual stream; LayerNorm outputs,
/// the attention input and output and the MLP activations are BF16.
pub(super) struct Activations {
    pub(super) x: Buf<f32>,
    pub(super) ln1: Buf<u16>,
    pub(super) mean1: Buf<f32>,
    pub(super) rstd1: Buf<f32>,
    pub(super) qkv: Buf<u16>,
    pub(super) y: Buf<u16>,
    pub(super) lse: Buf<f32>,
    pub(super) xmid: Buf<f32>,
    pub(super) ln2: Buf<u16>,
    pub(super) mean2: Buf<f32>,
    pub(super) rstd2: Buf<f32>,
    pub(super) fcpre: Buf<u16>,
    pub(super) fcact: Buf<u16>,
    pub(super) lnf: Buf<u16>,
    pub(super) meanf: Buf<f32>,
    pub(super) rstdf: Buf<f32>,
    pub(super) logits: Buf<f32>,
    pub(super) dlogits: Buf<u16>,
    pub(super) losses: Buf<f32>,
    pub(super) dx: Buf<f32>,
    pub(super) dx16: Buf<u16>,
    pub(super) dxmid: Buf<f32>,
    pub(super) dxmid16: Buf<u16>,
    pub(super) dln: Buf<f32>,
    pub(super) dfc: Buf<u16>,
    pub(super) dy: Buf<u16>,
    pub(super) dqkv: Buf<u16>,
    pub(super) delta: Buf<f32>,
    /// A bias gradient of one micro-batch, before it is added to the step's.
    pub(super) bgrad: Buf<f32>,
    pub(super) part: Buf<f32>,
    pub(super) part2: Buf<f32>,
    pub(super) norm_part: Buf<f64>,
    pub(super) norm: Buf<f64>,
    pub(super) clip: Buf<f32>,
    pub(super) scalars: Buf<f32>,
    pub(super) ids: Buf<u32>,
    pub(super) targets: Buf<u32>,
    pub(super) tok_start: Buf<u32>,
    pub(super) tok_order: Buf<u32>,
    /// Position of each input row, and its rows grouped by position.
    pub(super) pos_ids: Buf<u32>,
    pub(super) pos_start: Buf<u32>,
    pub(super) pos_order: Buf<u32>,
    /// Attention hole of each input row, isolated trace steps only (model/steps.rs).
    pub(super) holes: Buf<u32>,
}

/// Elements of the hole buffers for `rows` input rows: two per row with
/// isolated trace steps, none otherwise.
fn hole_len(has_holes: bool, rows: usize) -> usize {
    if has_holes { 2 * rows } else { 0 }
}

/// Device bytes, per sequence of a micro-batch, of the saved activations and
/// the per-step scratch: what grows with the micro-batch.
pub(super) fn bytes_per_sequence(layout: &Layout) -> usize {
    let c = layout.config;
    let (d, ff) = (c.d_model, c.d_ff);
    // Per position and layer: x, xmid (FP32); ln1, ln2, y (BF16); qkv; fcpre, fcact.
    let saved = c.n_layer * (8 * d + 6 * d + 6 * d + 4 * ff + 16);
    // Per position: dx, dxmid, dln (FP32) and their BF16 copies, dy, dqkv, dfc, lnf, x of the last layer.
    let scratch = 12 * d + 4 * d + 2 * d + 6 * d + 2 * ff + 2 * d + 4 * d + 24;
    c.ctx * (saved + scratch)
}

impl Activations {
    /// Buffers for micro-batches of `micro` sequences out of `batch`, logits
    /// chunks of `chunk` rows and a vocabulary padded to `vp`.
    pub(super) fn new(alloc: &mut Alloc, layout: &Layout, (batch, micro): (usize, usize), chunk: usize, vp: usize, has_holes: bool) -> Result<Self, GpuError> {
        let c = layout.config;
        let (l, d, ff) = (c.n_layer, c.d_model, c.d_ff);
        let (n, all) = (micro * c.ctx, batch * c.ctx);
        let (nd, heads) = (n * d, micro * c.n_head * c.ctx);
        let chunks = n.div_ceil(ROWS_PER_CHUNK);
        Ok(Self {
            x: alloc.zeros((l + 1) * nd)?,
            ln1: alloc.zeros(l * nd)?,
            mean1: alloc.zeros(l * n)?,
            rstd1: alloc.zeros(l * n)?,
            qkv: alloc.zeros(3 * l * nd)?,
            y: alloc.zeros(l * nd)?,
            lse: alloc.zeros(l * heads)?,
            xmid: alloc.zeros(l * nd)?,
            ln2: alloc.zeros(l * nd)?,
            mean2: alloc.zeros(l * n)?,
            rstd2: alloc.zeros(l * n)?,
            fcpre: alloc.zeros(l * n * ff)?,
            fcact: alloc.zeros(l * n * ff)?,
            lnf: alloc.zeros(nd)?,
            meanf: alloc.zeros(n)?,
            rstdf: alloc.zeros(n)?,
            logits: alloc.zeros(chunk * vp)?,
            dlogits: alloc.zeros(chunk * vp)?,
            losses: alloc.zeros(all)?,
            dx: alloc.zeros(nd)?,
            dx16: alloc.zeros(nd)?,
            dxmid: alloc.zeros(nd)?,
            dxmid16: alloc.zeros(nd)?,
            dln: alloc.zeros(nd)?,
            dfc: alloc.zeros(n * ff)?,
            dy: alloc.zeros(nd)?,
            dqkv: alloc.zeros(3 * nd)?,
            delta: alloc.zeros(heads)?,
            bgrad: alloc.zeros(if batch > micro { (3 * d).max(ff) } else { 0 })?,
            part: alloc.zeros(chunks * d)?,
            part2: alloc.zeros(chunks * d)?,
            norm_part: alloc.zeros(layout.total.div_ceil(NORM_CHUNK))?,
            norm: alloc.zeros(1)?,
            clip: alloc.zeros(1)?,
            scalars: alloc.zeros(4)?,
            ids: alloc.zeros(all)?,
            targets: alloc.zeros(all)?,
            tok_start: alloc.zeros(batch / micro * (c.vocab + 1))?,
            tok_order: alloc.zeros(all)?,
            pos_ids: alloc.zeros(all)?,
            pos_start: alloc.zeros(batch / micro * (c.ctx + 1))?,
            pos_order: alloc.zeros(all)?,
            holes: alloc.zeros(hole_len(has_holes, all))?,
        })
    }
}

/// Cacheable page-locked host memory, zero-filled. Copies from and to it
/// run asynchronously and can be captured in a graph, which records its
/// address.
pub(super) struct Pinned<T> {
    ctx: Arc<CudaContext>,
    ptr: *mut T,
    len: usize,
}

impl<T: ValidAsZeroBits> Pinned<T> {
    fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, GpuError> {
        let len = len.max(1);
        ctx.bind_to_thread().map_err(err)?;
        // SAFETY: a fresh page-aligned allocation of `len` elements, zero-filled
        // (a valid `T`) before any read.
        let ptr = unsafe {
            let ptr = drv::malloc_host(len * size_of::<T>(), 0).map_err(err)?.cast::<T>();
            ptr.write_bytes(0, len);
            ptr
        };
        Ok(Self { ctx: ctx.clone(), ptr, len })
    }

    pub(super) fn slice(&self) -> &[T] {
        // SAFETY: `len` initialized elements owned by `self`; callers read
        // only while no queued copy writes them (the stream is synchronized).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub(super) fn slice_mut(&mut self) -> &mut [T] {
        // SAFETY: as for `slice`, with exclusive access through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        // SAFETY: `ptr` came from `malloc_host` and is freed once, after every
        // graph that addresses it (the step graph is dropped first).
        self.ctx.record_err(unsafe { drv::free_host(self.ptr.cast()) });
    }
}

/// Page-locked host side of a step: its inputs, every micro-batch in order,
/// and its outputs.
pub(super) struct HostBatch {
    pub(super) ids: Pinned<u32>,
    pub(super) targets: Pinned<u32>,
    pub(super) tok_start: Pinned<u32>,
    pub(super) tok_order: Pinned<u32>,
    pub(super) pos_ids: Pinned<u32>,
    pub(super) pos_start: Pinned<u32>,
    pub(super) pos_order: Pinned<u32>,
    pub(super) holes: Pinned<u32>,
    /// Learning rate and the two AdamW bias corrections.
    pub(super) scalars: Pinned<f32>,
    pub(super) losses: Pinned<f32>,
    pub(super) norm: Pinned<f64>,
}

impl HostBatch {
    pub(super) fn new(ctx: &Arc<CudaContext>, layout: &Layout, (batch, micro): (usize, usize), has_holes: bool) -> Result<Self, GpuError> {
        let all = batch * layout.config.ctx;
        Ok(Self {
            ids: Pinned::new(ctx, all)?,
            targets: Pinned::new(ctx, all)?,
            tok_start: Pinned::new(ctx, batch / micro * (layout.config.vocab + 1))?,
            tok_order: Pinned::new(ctx, all)?,
            pos_ids: Pinned::new(ctx, all)?,
            pos_start: Pinned::new(ctx, batch / micro * (layout.config.ctx + 1))?,
            pos_order: Pinned::new(ctx, all)?,
            holes: Pinned::new(ctx, hole_len(has_holes, all))?,
            scalars: Pinned::new(ctx, 4)?,
            losses: Pinned::new(ctx, all)?,
            norm: Pinned::new(ctx, 1)?,
        })
    }
}
