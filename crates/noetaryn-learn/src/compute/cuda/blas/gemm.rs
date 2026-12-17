// SPDX-License-Identifier: Apache-2.0
//! Row-major description of one matrix product and its operands.

/// Element type of a product's result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Out {
    Bf16,
    F32,
}

/// Work fused into a product after the FP32 accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Epilogue {
    /// `D = A·B (+ D)`.
    Plain,
    /// `D = A·B (+ D) + bias`; the bias (one value per output column) has
    /// the result's element type.
    Bias,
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
/// is k×n.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// A is stored k×m and used transposed.
    pub ta: bool,
    /// B is stored n×k and used transposed.
    pub tb: bool,
    pub out: Out,
    /// Adds the product to the existing D instead of overwriting it.
    pub accumulate: bool,
    pub epilogue: Epilogue,
}

/// Device addresses of a product's operands. `bias` and `aux` are read only
/// by the epilogues that use them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Operands {
    pub a: u64,
    pub b: u64,
    pub d: u64,
    pub bias: u64,
    pub aux: u64,
}
