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
mod launch;
pub mod attention;
pub mod backbone;
pub mod blas;
pub mod infer;
pub mod mixed;
pub mod muon;

use std::fmt;
use std::io;

use buffers::*;
use launch::*;

pub use buffers::DeviceMemory;

#[derive(Debug)]
pub struct GpuError(pub String);

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

impl From<GpuError> for io::Error {
    fn from(e: GpuError) -> Self {
        io::Error::other(e.0)
    }
}

fn err(e: impl fmt::Debug) -> GpuError {
    GpuError(format!("{e:?}"))
}

/// Serializes the tests that use the device. A stream capture in one test
/// must not overlap the module loads, allocations or synchronizations of
/// another in the same process: CUDA invalidates the capture.
#[cfg(test)]
fn device_lock() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// True when the CUDA driver, NVRTC and cuBLASLt libraries can be loaded.
pub fn libraries_present() -> Result<(), GpuError> {
    // SAFETY: each call only tries to load the library and reports success.
    let found = unsafe {
        [
            ("CUDA driver", cudarc::driver::sys::is_culib_present()),
            ("NVRTC", cudarc::nvrtc::sys::is_culib_present()),
            ("cuBLASLt", cudarc::cublaslt::sys::is_culib_present()),
        ]
    };
    let missing: Vec<&str> = found.iter().filter(|(_, ok)| !ok).map(|(n, _)| *n).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(GpuError(format!(
            "CUDA libraries not found: {} (install the CUDA 13.1 NVRTC and cuBLAS packages, which hold cuBLASLt; see docs/architecture/ACCELERATION.md)",
            missing.join(", ")
        )))
    }
}
