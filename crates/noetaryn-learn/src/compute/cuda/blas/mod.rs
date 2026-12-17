// SPDX-License-Identifier: Apache-2.0
//! Tensor-core matrix products through cuBLASLt: BF16 operands, FP32
//! accumulation, BF16 or FP32 results, and work fused after the
//! accumulation (bias, GELU with its stored pre-activation, the GELU
//! derivative, the bias gradient of a weight product). Products are described row-major. Each distinct product is
//! planned once (descriptors and algorithm) and then reused, so a training
//! step issues no planning work and can be captured in a CUDA graph.

mod gemm;
mod lt;
mod plan;
#[cfg(test)]
mod tests;

use super::{err, Buf, GpuError};
use plan::Plan;

pub use gemm::{Epilogue, Gemm, Operands, Out};
pub use lt::Lt;
