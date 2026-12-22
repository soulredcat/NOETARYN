// SPDX-License-Identifier: Apache-2.0
//! CUDA backend: the training and evaluation path of `noetaryn-learn`
//! (ADR-022, ADR-026).
//!
//! It implements the model of [`crate::model`]; [`crate::compute::cpu::reference`]
//! is the oracle it is verified against (tests and `noetaryn-learn gpu-check`).
//! - [`blas`]: cuBLASLt matrix products with fused epilogues and measured
//!   algorithms.
//! - [`attention`]: NOETARYN's own causal attention kernels.
//! - [`backbone`]: the hybrid Gated DeltaNet-2 backbone (FP32 prototype).
//! - [`mixed`]: the mixed-precision training step (BF16 products, FP32
//!   master weights), replayed as one CUDA graph.
//! - [`infer`]: FP32 evaluation with a key-value cache.
//! - [`muon`]: the backbone's Muon/AdamW hybrid update.
//!
//! Everything else is a small kernel compiled for the device at start-up
//! with NVRTC. Each engine issues its work on one stream and every reduction
//! has a fixed order (no floating-point atomics), so a run is bitwise
//! reproducible on the same device, driver and library versions. The CUDA
//! driver, NVRTC and cuBLASLt are loaded at run time; requirements are in
//! docs/architecture/ACCELERATION.md.

mod buffers;
mod device;
mod error;
mod launch;
pub mod attention;
pub mod backbone;
pub mod blas;
pub mod infer;
pub mod mixed;
pub mod muon;

use buffers::*;
use launch::*;

pub use buffers::DeviceMemory;
pub use device::*;
pub use error::*;
