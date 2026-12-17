// SPDX-License-Identifier: Apache-2.0
//! Device buffers: allocations with their addresses, saved activations and scratch.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use serde::{Deserialize, Serialize};

/// A device allocation and its address. Kept alive by the engine; all work
/// runs on the engine's single stream, so no per-use synchronization.
pub(super) struct Buf<T> {
    pub(super) _slice: CudaSlice<T>,
    pub(super) ptr: u64,
}

impl<T> Buf<T> {
    pub(super) fn new(slice: CudaSlice<T>, stream: &Arc<CudaStream>) -> Self {
        let ptr = {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        };
        Self { _slice: slice, ptr }
    }
}

impl Buf<f32> {
    pub(super) fn at(&self, offset: usize) -> u64 {
        self.ptr + 4 * offset as u64
    }
}

/// Saved activations (all layers) and per-step scratch.
pub(super) struct Acts {
    pub(super) x: Buf<f32>,
    pub(super) ln1: Buf<f32>,
    pub(super) mean1: Buf<f32>,
    pub(super) rstd1: Buf<f32>,
    pub(super) q: Buf<f32>,
    pub(super) k: Buf<f32>,
    pub(super) v: Buf<f32>,
    pub(super) att: Buf<f32>,
    pub(super) y: Buf<f32>,
    pub(super) xmid: Buf<f32>,
    pub(super) ln2: Buf<f32>,
    pub(super) mean2: Buf<f32>,
    pub(super) rstd2: Buf<f32>,
    pub(super) fcpre: Buf<f32>,
    pub(super) fcact: Buf<f32>,
    pub(super) lnf: Buf<f32>,
    pub(super) meanf: Buf<f32>,
    pub(super) rstdf: Buf<f32>,
    pub(super) qkv: Buf<f32>,
    pub(super) yh: Buf<f32>,
    pub(super) logits: Buf<f32>,
    pub(super) losses: Buf<f32>,
    pub(super) dx: Buf<f32>,
    pub(super) dxmid: Buf<f32>,
    pub(super) dln: Buf<f32>,
    pub(super) dy: Buf<f32>,
    pub(super) dyh: Buf<f32>,
    pub(super) dqh: Buf<f32>,
    pub(super) dkh: Buf<f32>,
    pub(super) dvh: Buf<f32>,
    pub(super) datt: Buf<f32>,
    pub(super) dfc: Buf<f32>,
    pub(super) dqkv: Buf<f32>,
    pub(super) part: Buf<f32>,
    pub(super) part2: Buf<f32>,
    pub(super) norm_part: Buf<f64>,
    pub(super) ids: Buf<u32>,
    pub(super) targets: Buf<u32>,
    pub(super) tok_start: Buf<u32>,
    pub(super) tok_order: Buf<u32>,
}

/// Device memory held by the engine and the device totals at creation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeviceMemory {
    pub engine_bytes: u64,
    pub device_free_bytes: u64,
    pub device_total_bytes: u64,
}
