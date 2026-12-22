// SPDX-License-Identifier: Apache-2.0
//! The Muon/AdamW hybrid optimizer of the backbone on the device: global
//! clipping, Muon with FP32 Newton–Schulz products for the projection
//! matrices and AdamW for every other tensor, in agreement with its CPU
//! reference [`crate::backbone::update`], which [`parity`] checks. Kernels
//! are CUDA C++ in `update.cu`, compiled with NVRTC.

mod parity;
#[cfg(test)]
mod tests;
mod update;

pub use parity::{parity, OptimizerParity};
pub use update::HybridUpdate;
