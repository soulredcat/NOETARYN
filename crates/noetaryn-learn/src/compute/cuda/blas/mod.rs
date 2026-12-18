// SPDX-License-Identifier: Apache-2.0
//! Matrix products through cuBLASLt: BF16 operands on the tensor cores or
//! FP32 operands at full precision, FP32 accumulation, BF16 or FP32
//! results, and work fused after the accumulation (bias, GELU with or
//! without its stored pre-activation, the GELU derivative, the bias gradient
//! of a weight product). Products are described row-major. Each distinct product is
//! planned once (descriptors and algorithm) and then reused, so a training
//! step issues no planning work and can be captured in a CUDA graph. The
//! algorithm is cuBLASLt's heuristic first choice, or, for a measured
//! handle, the fastest candidate, kept in the algorithm table ([`tune`]).

mod gemm;
mod lt;
mod plan;
#[cfg(test)]
mod tests;
mod tune;

use super::{err, Buf, GpuError};
use plan::Plan;

pub use gemm::{Elem, Epilogue, Gemm, Operands};
pub use lt::{version, Lt};
pub use tune::table_dir;
