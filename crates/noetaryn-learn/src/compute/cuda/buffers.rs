// SPDX-License-Identifier: Apache-2.0
//! Device buffers: allocations with their addresses, and engine memory.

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

    /// Address of element `offset`.
    pub(super) fn at(&self, offset: usize) -> u64 {
        self.ptr + (size_of::<T>() * offset) as u64
    }
}

/// Device memory held by the engine and the device totals at creation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeviceMemory {
    pub engine_bytes: u64,
    pub device_free_bytes: u64,
    pub device_total_bytes: u64,
}
