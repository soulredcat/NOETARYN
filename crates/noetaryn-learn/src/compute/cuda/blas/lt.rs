// SPDX-License-Identifier: Apache-2.0
//! The cuBLASLt handle, its workspace and the plan cache; issues products.

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::cublaslt::{result as lt, sys};
use cudarc::driver::CudaStream;

use super::*;

/// Workspace for split reductions inside cuBLASLt kernels.
const WORKSPACE_BYTES: usize = 32 << 20;
/// Alignment, in bytes, every operand address must have.
pub(super) const ALIGN: u64 = 16;

/// cuBLASLt handle, workspace and the plans of every product run so far.
pub struct Lt {
    handle: sys::cublasLtHandle_t,
    stream: Arc<CudaStream>,
    workspace: Buf<u8>,
    plans: RefCell<HashMap<Gemm, Plan>>,
}

impl std::fmt::Debug for Lt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lt").field("plans", &self.plans.borrow().len()).finish_non_exhaustive()
    }
}

impl Lt {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, GpuError> {
        let handle = lt::create_handle().map_err(err)?;
        let workspace = Buf::new(stream.alloc_zeros::<u8>(WORKSPACE_BYTES).map_err(err)?, &stream);
        Ok(Self { handle, stream, workspace, plans: RefCell::new(HashMap::new()) })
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
            Entry::Vacant(e) => e.insert(Plan::new(self.handle, &g, WORKSPACE_BYTES)?),
        };
        // SAFETY: the plan's descriptors are live; the operand addresses are
        // guaranteed by the caller; alpha and beta are host scalars that
        // cuBLASLt reads before this call returns.
        unsafe {
            plan.set_pointers(&g, ops)?;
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
                &plan.algo,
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
