// SPDX-License-Identifier: Apache-2.0
//! cuBLASLt descriptors, matrix layouts and the candidate algorithms of one
//! product.
//!
//! A row-major matrix is the column-major view of its transpose, so the
//! row-major `D = op(A)·op(B)` is issued as the column-major
//! `Dᵀ = op(B)ᵀ·op(A)ᵀ`: cuBLASLt's first operand is the row-major B and
//! its second the row-major A.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::null_mut;

use cudarc::cublaslt::{result as lt, sys};

use super::lt::ALIGN;
use super::*;

/// The most candidate algorithms asked of cuBLASLt's heuristic.
const CANDIDATES: usize = 16;

/// The numerical implementation of BF16 products on tensor cores, in
/// cuBLASLt's flags (`cublasLtNumericalImplFlags_t`): HMMA (`0x2`), an FP32
/// accumulator (`0x2 << 8`) and BF16 inputs (`0x2 << 16`). Under
/// `CUBLAS_COMPUTE_32F_FAST_16BF` cuBLASLt also offers FP32 (`0x80201`) and
/// TF32 (`0x40202`) algorithms, so [`Elem::F32AsBf16`] keeps only these.
const BF16_TENSOR_CORES: u64 = 0x02 | 0x02 << 8 | 0x02 << 16;
/// The flags' operation, accumulator and input fields.
const IMPLEMENTATION_FIELDS: u64 = 0xff_ffff;

/// The numerical implementation flags of an algorithm, `None` when cuBLASLt
/// cannot report them.
fn implementation(algo: &sys::cublasLtMatmulAlgo_t) -> Option<u64> {
    let (mut flags, mut written) = (0u64, 0usize);
    // SAFETY: the attribute is a uint64_t and the output buffer has that
    // size; the algorithm is live for the query.
    let status = unsafe {
        sys::cublasLtMatmulAlgoCapGetAttribute(algo, sys::cublasLtMatmulAlgoCapAttributes_t::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, (&raw mut flags).cast(), size_of::<u64>(), &mut written)
    };
    (status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && written == size_of::<u64>()).then_some(flags & IMPLEMENTATION_FIELDS)
}

pub(super) struct Plan {
    pub(super) desc: sys::cublasLtMatmulDesc_t,
    /// cuBLASLt's first operand: the row-major B.
    pub(super) lt_a: sys::cublasLtMatrixLayout_t,
    /// cuBLASLt's second operand: the row-major A.
    pub(super) lt_b: sys::cublasLtMatrixLayout_t,
    pub(super) d: sys::cublasLtMatrixLayout_t,
    /// The algorithm issued: the heuristic's first choice unless measured.
    pub(super) algo: sys::cublasLtMatmulAlgo_t,
    /// The numerical implementation every algorithm must have (`None`: any).
    required: Option<u64>,
    /// Every algorithm that can run the product within the workspace, in the
    /// heuristic's order.
    pub(super) candidates: Vec<sys::cublasLtMatmulAlgo_t>,
}

/// Sets one descriptor attribute from a host value.
///
/// # Safety
/// `desc` must be live and `T` the attribute's C type.
unsafe fn set<T>(desc: sys::cublasLtMatmulDesc_t, attr: sys::cublasLtMatmulDescAttributes_t, value: &T) -> Result<(), GpuError> {
    // SAFETY: guaranteed by the caller; cuBLASLt copies the value.
    unsafe { lt::set_matmul_desc_attribute(desc, attr, (value as *const T).cast(), size_of::<T>()) }.map_err(err)
}

impl Plan {
    /// Check a stored descriptor independently of the current top-N
    /// heuristic results. cuBLASLt can change their opaque representation
    /// or ranking between handles even for an unchanged operation.
    pub(super) fn supports_algorithm(&self, handle: sys::cublasLtHandle_t, algo: &sys::cublasLtMatmulAlgo_t, workspace: usize) -> bool {
        use sys::cublasLtMatmulAlgoCapAttributes_t as C;
        if !self.implements(algo) {
            return false;
        }
        use sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
        // SAFETY: the heuristic result is plain output data.
        let mut result = unsafe { std::mem::zeroed::<sys::cublasLtMatmulHeuristicResult_t>() };
        // SAFETY: the descriptors, handle, stored algorithm and result are live.
        let status = unsafe {
            sys::cublasLtMatmulAlgoCheck(handle, self.desc, self.lt_a, self.lt_b, self.d, self.d, algo, &mut result)
        };
        if status != CUBLAS_STATUS_SUCCESS || result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > workspace {
            return false;
        }
        let attributes = [C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                          C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, C::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES];
        attributes.into_iter().all(|attribute| {
            let (mut alignment, mut written) = (0u32, 0usize);
            // SAFETY: each attribute is a uint32_t and the output buffer
            // has that size. The stored algorithm is live for the check.
            let status = unsafe { sys::cublasLtMatmulAlgoCapGetAttribute(algo, attribute, (&raw mut alignment).cast(),
                size_of::<u32>(), &mut written) };
            status == CUBLAS_STATUS_SUCCESS && written == size_of::<u32>() && u64::from(alignment) <= ALIGN
        })
    }

    pub(super) fn new(handle: sys::cublasLtHandle_t, g: &Gemm, workspace: usize) -> Result<Self, GpuError> {
        use sys::cublasLtEpilogue_t as E;
        use sys::cublasLtMatmulDescAttributes_t as A;
        use sys::cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        // The transpose attributes are cublasOperation_t, an int32: CUBLAS_OP_N = 0, CUBLAS_OP_T = 1.
        let op = |t: bool| i32::from(t);
        let (m, n, k) = (g.m as u64, g.n as u64, g.k as u64);
        if g.out == Elem::F32AsBf16 {
            return Err(GpuError(format!("{g:?}: F32AsBf16 is an operand type, not a result type")));
        }
        use sys::cublasComputeType_t::{CUBLAS_COMPUTE_32F, CUBLAS_COMPUTE_32F_FAST_16BF};
        let compute = if g.input == Elem::F32AsBf16 { CUBLAS_COMPUTE_32F_FAST_16BF } else { CUBLAS_COMPUTE_32F };
        let desc = lt::create_matmul_desc(compute, CUDA_R_32F).map_err(err)?;
        let algo = sys::cublasLtMatmulAlgo_t { data: [0; 8] };
        let required = (g.input == Elem::F32AsBf16).then_some(BF16_TENSOR_CORES);
        let mut plan = Self { desc, lt_a: null_mut(), lt_b: null_mut(), d: null_mut(), algo, required, candidates: Vec::new() };
        let (lda, ldb) = (g.lda as i64, g.ldb as i64);
        let elem = |e: Elem| match e {
            Elem::Bf16 => CUDA_R_16BF,
            Elem::F32 | Elem::F32AsBf16 => CUDA_R_32F,
        };
        let input = elem(g.input);
        plan.lt_a = if g.tb { lt::create_matrix_layout(input, k, n, ldb) } else { lt::create_matrix_layout(input, n, k, ldb) }.map_err(err)?;
        plan.lt_b = if g.ta { lt::create_matrix_layout(input, m, k, lda) } else { lt::create_matrix_layout(input, k, m, lda) }.map_err(err)?;
        let out = elem(g.out);
        plan.d = lt::create_matrix_layout(out, n, m, g.ldd as i64).map_err(err)?;
        let (epilogue, bias_type) = match g.epilogue {
            Epilogue::Plain => (E::CUBLASLT_EPILOGUE_DEFAULT, None),
            Epilogue::Bias => (E::CUBLASLT_EPILOGUE_BIAS, Some(out)),
            Epilogue::GeluBias => (E::CUBLASLT_EPILOGUE_GELU_BIAS, Some(out)),
            Epilogue::GeluAuxBias => (E::CUBLASLT_EPILOGUE_GELU_AUX_BIAS, Some(CUDA_R_16BF)),
            Epilogue::DGelu => (E::CUBLASLT_EPILOGUE_DGELU, None),
            Epilogue::BiasGradOfB => (E::CUBLASLT_EPILOGUE_BGRADA, Some(CUDA_R_32F)),
        };
        // SAFETY: `desc` is live and every value has its attribute's C type.
        unsafe {
            set(desc, A::CUBLASLT_MATMUL_DESC_TRANSA, &op(g.tb))?;
            set(desc, A::CUBLASLT_MATMUL_DESC_TRANSB, &op(g.ta))?;
            set(desc, A::CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)?;
            if let Some(t) = bias_type {
                set(desc, A::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &t)?;
            }
            if matches!(g.epilogue, Epilogue::GeluAuxBias | Epilogue::DGelu) {
                set(desc, A::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &(n as i64))?;
                set(desc, A::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, &CUDA_R_16BF)?;
            }
        }
        use sys::cublasLtMatmulPreferenceAttributes_t as P;
        let pref = lt::create_matmul_pref().map_err(err)?;
        let (bytes, align, mask) = (workspace as u64, ALIGN as u32, required.unwrap_or(u64::MAX));
        // Operands may start at any 16-byte boundary (cuBLASLt otherwise assumes 256).
        let aligned = [P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES];
        // SAFETY: an all-zero heuristic result is plain data, overwritten by the query.
        let mut results = vec![unsafe { std::mem::zeroed::<sys::cublasLtMatmulHeuristicResult_t>() }; CANDIDATES];
        let mut count = 0;
        // SAFETY: `pref` is live; the workspace attribute is a uint64_t and the
        // alignments are uint32_t. The layouts and descriptor are live and
        // `results` holds CANDIDATES entries; `pref` is destroyed once, after
        // the query.
        let found = unsafe {
            lt::set_matmul_pref_attribute(pref, P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, (&raw const bytes).cast(), size_of::<u64>())
                .and_then(|()| aligned.iter().try_for_each(|&a| lt::set_matmul_pref_attribute(pref, a, (&raw const align).cast(), size_of::<u32>())))
                .and_then(|()| lt::set_matmul_pref_attribute(pref, P::CUBLASLT_MATMUL_PREF_IMPL_MASK, (&raw const mask).cast(), size_of::<u64>()))
                .and_then(|()| sys::cublasLtMatmulAlgoGetHeuristic(handle, desc, plan.lt_a, plan.lt_b, plan.d, plan.d, pref, CANDIDATES as i32, results.as_mut_ptr(), &mut count).result())
                .map_err(err)
        };
        // SAFETY: created above and not used again.
        unsafe { lt::destroy_matmul_pref(pref) }.map_err(err)?;
        found?;
        let usable = |r: &&sys::cublasLtMatmulHeuristicResult_t| r.state == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && r.workspaceSize <= workspace && plan.implements(&r.algo);
        plan.candidates = results.iter().take(count.max(0) as usize).filter(usable).map(|r| r.algo).collect();
        plan.algo = *plan.candidates.first().ok_or_else(|| GpuError(format!("no cuBLASLt algorithm for {g:?}")))?;
        Ok(plan)
    }

    /// Whether an algorithm has the numerical implementation the product requires.
    fn implements(&self, algo: &sys::cublasLtMatmulAlgo_t) -> bool {
        self.required.is_none_or(|want| implementation(algo) == Some(want))
    }

    /// Points the epilogue at this call's bias and auxiliary buffers.
    ///
    /// # Safety
    /// The descriptor must be live; the addresses are the caller's operands.
    pub(super) unsafe fn set_pointers(&self, g: &Gemm, ops: Operands) -> Result<(), GpuError> {
        use sys::cublasLtMatmulDescAttributes_t as A;
        let (bias, aux) = (ops.bias as *const c_void, ops.aux as *const c_void);
        // SAFETY: guaranteed by the caller; pointer attributes are `void*`.
        unsafe {
            if matches!(g.epilogue, Epilogue::Bias | Epilogue::GeluBias | Epilogue::GeluAuxBias | Epilogue::BiasGradOfB) {
                set(self.desc, A::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias)?;
            }
            if matches!(g.epilogue, Epilogue::GeluAuxBias | Epilogue::DGelu) {
                set(self.desc, A::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &aux)?;
            }
        }
        Ok(())
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: each object was created by `new` and is destroyed once.
        unsafe {
            for layout in [self.lt_a, self.lt_b, self.d] {
                if !layout.is_null() {
                    lt::destroy_matrix_layout(layout).ok();
                }
            }
            lt::destroy_matmul_desc(self.desc).ok();
        }
    }
}
