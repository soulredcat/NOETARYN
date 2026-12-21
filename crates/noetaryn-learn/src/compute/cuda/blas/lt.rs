// SPDX-License-Identifier: Apache-2.0
//! The cuBLASLt handle, its workspace and the plan cache; issues products
//! and measures their algorithms.

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use cudarc::cublaslt::sys::cublasLtMatmulAlgo_t as Algo;
use cudarc::cublaslt::{result as lt, sys};
use cudarc::driver::sys::{CUevent_flags, CUstreamCaptureStatus};
use cudarc::driver::{result as driver, CudaStream};

use super::tune::Table;
use super::*;

/// Workspace for split reductions inside cuBLASLt kernels.
const WORKSPACE_BYTES: usize = 32 << 20;
/// Alignment, in bytes, every operand address must have.
pub(super) const ALIGN: u64 = 16;
/// A candidate's time is the fastest of TRIALS runs of REPEATS products.
const TRIALS: usize = 3;
const REPEATS: usize = 4;

/// The loaded cuBLASLt's version: major·10000 + minor·100 + patch.
pub fn version() -> usize {
    // SAFETY: reports the version of the loaded library.
    unsafe { sys::cublasLtGetVersion() }
}

/// cuBLASLt handle, workspace and the plans of every product run so far.
pub struct Lt {
    handle: sys::cublasLtHandle_t,
    stream: Arc<CudaStream>,
    workspace: Buf<u8>,
    plans: RefCell<HashMap<Gemm, Plan>>,
    /// The algorithm table of a measured handle.
    table: Option<Table>,
}

impl std::fmt::Debug for Lt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lt").field("plans", &self.plans.borrow().len()).finish_non_exhaustive()
    }
}

impl Lt {
    /// Issues each product with cuBLASLt's heuristic first choice, which
    /// depends only on the device and the library version.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, GpuError> {
        Self::with(stream, None)
    }

    /// Issues each product with the fastest of cuBLASLt's candidates,
    /// measured on the product's first use and kept in the algorithm table
    /// in `dir` ([`table_dir`](super::table_dir); `None`: this process
    /// only). A product must not be issued for the first time while the
    /// stream is capturing a graph.
    pub fn measured(stream: Arc<CudaStream>, dir: Option<&Path>) -> Result<Self, GpuError> {
        let table = Table::open(&stream, dir)?;
        Self::with(stream, Some(table))
    }

    fn with(stream: Arc<CudaStream>, table: Option<Table>) -> Result<Self, GpuError> {
        let handle = lt::create_handle().map_err(err)?;
        let workspace = Buf::new(stream.alloc_zeros::<u8>(WORKSPACE_BYTES).map_err(err)?, &stream);
        Ok(Self { handle, stream, workspace, plans: RefCell::new(HashMap::new()), table })
    }

    /// Issues `g` on the stream.
    ///
    /// # Safety
    /// Every address in `ops` that `g` reads or writes must point into a live
    /// device buffer on the stream's context holding the operand at the
    /// shape `g` describes (row-major, densely packed).
    pub unsafe fn run(&self, g: Gemm, ops: Operands) -> Result<(), GpuError> {
        if [ops.a, ops.b, ops.c, ops.d, ops.bias, ops.aux].iter().any(|p| p % ALIGN != 0) {
            return Err(GpuError(format!("cuBLASLt operands of {g:?} are not {ALIGN}-byte aligned")));
        }
        let mut plans = self.plans.borrow_mut();
        let plan = match plans.entry(g) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let mut plan = Plan::new(self.handle, &g, WORKSPACE_BYTES)?;
                if let Some(table) = &self.table {
                    // SAFETY: the operands are guaranteed by the caller.
                    plan.algo = unsafe { self.choose(table, &g, &plan, ops) }?;
                }
                e.insert(plan)
            }
        };
        // SAFETY: the plan is live; the operands are guaranteed by the caller.
        unsafe {
            plan.set_pointers(&g, ops)?;
            self.issue(&g, plan, ops, &plan.algo)
        }
    }

    /// The recorded algorithm of `g`, else the fastest candidate, measured
    /// now on the caller's operands. Results the product overwrites anyway
    /// are measured in place; an accumulating D is kept and restored.
    ///
    /// # Safety
    /// As for [`Lt::run`].
    unsafe fn choose(&self, table: &Table, g: &Gemm, plan: &Plan, ops: Operands) -> Result<Algo, GpuError> {
        // SAFETY: the plan is live; the operands are guaranteed by the caller.
        unsafe { plan.set_pointers(g, ops) }?;
        let supported = |algo: &Algo| plan.candidates.contains(algo) || plan.supports_algorithm(self.handle, algo, WORKSPACE_BYTES);
        if let Some(algo) = table.get(g, supported) {
            return Ok(algo);
        }
        if plan.candidates.len() == 1 {
            return table.record(g, plan.candidates[0], supported);
        }
        if self.stream.capture_status().map_err(err)? != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(GpuError(format!("cuBLASLt product {g:?} is first issued while capturing a graph: its algorithm cannot be measured")));
        }
        let size = match g.out {
            Elem::Bf16 => 2,
            Elem::F32 => 4,
        };
        let bytes = ((g.m - 1) * g.ldd + g.n) * size;
        let kept = if g.accumulate && ops.c == 0 { Some(Buf::new(self.stream.alloc_zeros::<u8>(bytes).map_err(err)?, &self.stream)) } else { None };
        let copy = |dst: u64, src: u64| {
            // SAFETY: both ranges are `bytes` long and live on the stream.
            unsafe { driver::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream()) }.map_err(err)
        };
        if let Some(k) = &kept {
            copy(k.ptr, ops.d)?;
        }
        let timed = || self.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).map_err(err);
        let mut best = (f32::INFINITY, plan.candidates[0]);
        for algo in &plan.candidates {
            // A candidate that refuses these operands is passed over.
            // SAFETY: as above.
            if unsafe { self.issue(g, plan, ops, algo) }.is_err() {
                continue;
            }
            for _ in 0..TRIALS {
                let start = timed()?;
                for _ in 0..REPEATS {
                    // SAFETY: as above.
                    unsafe { self.issue(g, plan, ops, algo) }?;
                }
                let end = timed()?;
                end.synchronize().map_err(err)?;
                let ms = start.elapsed_ms(&end).map_err(err)?;
                if ms < best.0 {
                    best = (ms, *algo);
                }
            }
        }
        if let Some(k) = &kept {
            copy(ops.d, k.ptr)?;
        }
        table.record(g, best.1, supported)
    }

    /// Issues `g` with `algo`.
    ///
    /// # Safety
    /// The plan's pointers are set for `ops`; as for [`Lt::run`].
    unsafe fn issue(&self, g: &Gemm, plan: &Plan, ops: Operands, algo: &Algo) -> Result<(), GpuError> {
        // SAFETY: the plan's descriptors are live; the operand addresses are
        // guaranteed by the caller; alpha and beta are host scalars that
        // cuBLASLt reads before this call returns.
        unsafe {
            let (alpha, beta) = (1f32, if g.accumulate { 1f32 } else { 0f32 });
            let d = ops.d as *mut c_void;
            let c = if ops.c == 0 { d } else { ops.c as *mut c_void };
            lt::matmul(
                self.handle,
                plan.desc,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                // Column-major view of row-major storage: Dᵀ = op(B)ᵀ·op(A)ᵀ.
                ops.b as *const c_void,
                plan.lt_a,
                ops.a as *const c_void,
                plan.lt_b,
                c,
                plan.d,
                d,
                plan.d,
                algo,
                self.workspace.ptr as *mut c_void,
                WORKSPACE_BYTES,
                self.stream.cu_stream().cast(),
            )
            .map_err(|e| GpuError(format!("cuBLASLt product {g:?}: {e:?}")))
        }
    }
}

impl Drop for Lt {
    fn drop(&mut self) {
        self.plans.borrow_mut().clear();
        // SAFETY: the handle was created by `new` and is destroyed once; the
        // plans that used it were dropped above.
        unsafe { lt::destroy_handle(self.handle) }.ok();
    }
}
