// SPDX-License-Identifier: Apache-2.0
//! Row-major description of one matrix product and its operands.

/// Element type of a product's operands or result. FP32 operands multiply
/// at full FP32 precision (never TF32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Elem {
    Bf16,
    F32,
    /// FP32 in memory, rounded to BF16 as cuBLASLt loads it
    /// (`CUBLAS_COMPUTE_32F_FAST_16BF`): the products run on BF16 tensor
    /// cores and accumulate in FP32. An operand type only; a result is
    /// never of it.
    F32AsBf16,
}

impl Elem {
    /// Bytes of one element in memory.
    pub fn bytes(self) -> usize {
        match self {
            Elem::Bf16 => 2,
            Elem::F32 | Elem::F32AsBf16 => 4,
        }
    }
}

/// Work fused into a product after the FP32 accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Epilogue {
    /// `D = A·B (+ D)`.
    Plain,
    /// `D = A·B (+ D) + bias`; the bias (one value per output column) has
    /// the result's element type.
    Bias,
    /// `D = gelu(A·B + bias)`; the bias has the result's element type.
    GeluBias,
    /// `D = gelu(A·B + bias)` with the pre-activation `A·B + bias` stored in
    /// `aux`; bias and aux are BF16.
    GeluAuxBias,
    /// `D = (A·B) ∘ gelu'(aux)`: the gradient of the pre-activation. Its
    /// bias gradient comes from the weight gradient that consumes D
    /// ([`Epilogue::BiasGradOfB`]), in FP32.
    DGelu,
    /// A weight gradient `D = op(A)·B (+ D)` whose B is the output gradient
    /// dY: the column sums of dY are written to `bias` in FP32.
    BiasGradOfB,
}

/// A row-major product `D[m×n] = op(A)·op(B)`, where op(A) is m×k and op(B)
/// is k×n. Leading dimensions are row strides in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// A is stored k×m and used transposed.
    pub ta: bool,
    /// B is stored n×k and used transposed.
    pub tb: bool,
    pub lda: usize,
    pub ldb: usize,
    pub ldd: usize,
    /// Element type of A and B.
    pub input: Elem,
    pub out: Elem,
    /// Adds the summand C (D itself unless [`Operands::c`] is given) to the product.
    pub accumulate: bool,
    pub epilogue: Epilogue,
}

impl Gemm {
    /// `D = op(A)·op(B)` of densely packed BF16 operands, overwriting an FP32 D.
    pub fn new(m: usize, n: usize, k: usize, ta: bool, tb: bool) -> Self {
        let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
        Self { m, n, k, ta, tb, lda, ldb, ldd: n, input: Elem::Bf16, out: Elem::F32, accumulate: false, epilogue: Epilogue::Plain }
    }
}

/// Device addresses of a product's operands, each aligned to 16 bytes. `c`
/// is the summand of an accumulating product (0: D itself); `bias` and
/// `aux` are read only by the epilogues that use them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Operands {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
    pub bias: u64,
    pub aux: u64,
}
