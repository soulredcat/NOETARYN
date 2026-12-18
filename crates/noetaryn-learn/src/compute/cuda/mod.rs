// SPDX-License-Identifier: Apache-2.0
//! CUDA training backend: the training path of `noetaryn-learn` (ADR-022).
//!
//! Implements the model of [`crate::model`] and the AdamW step for a whole
//! batch at once; [`crate::compute::cpu::reference`] is the oracle it is verified against.
//! Dense products run through cuBLAS SGEMM in full FP32 (default math mode:
//! no TF32 or reduced-precision reductions); everything else is a small
//! kernel compiled for the device at start-up with NVRTC. All work is issued
//! on one stream and every reduction has a fixed order (no atomics), so a
//! run is bitwise reproducible on the same device, driver and library
//! versions. Results agree with the CPU reference to floating-point rounding
//! (checked by `noetaryn-learn gpu-check`), not bitwise.
//!
//! The CUDA driver, NVRTC and cuBLAS are loaded at run time; requirements
//! are in docs/architecture/ACCELERATION.md. BF16 tensor-core products are in [`matmul`].
//! The maximal engine (ADR-026) is built from [`blas`] (cuBLASLt products with
//! fused epilogues), [`attention`] (NOETARYN's own attention kernels) and
//! [`mixed`] (the mixed-precision training step) and [`infer`] (FP32
//! evaluation with a key-value cache).

mod buffers;
mod engine;
mod gradients;
mod launch;
pub mod attention;
pub mod blas;
pub mod infer;
pub mod matmul;
pub mod mixed;
#[cfg(test)]
mod tests;
mod update;

use std::fmt;
use std::io;

use buffers::*;
use launch::*;

pub use buffers::DeviceMemory;
pub use engine::GpuEngine;
pub use update::GpuStepper;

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

/// True when the CUDA driver, NVRTC, cuBLAS and cuBLASLt libraries can be loaded.
pub fn libraries_present() -> Result<(), GpuError> {
    // SAFETY: each call only tries to load the library and reports success.
    let found = unsafe {
        [
            ("CUDA driver", cudarc::driver::sys::is_culib_present()),
            ("NVRTC", cudarc::nvrtc::sys::is_culib_present()),
            ("cuBLAS", cudarc::cublas::sys::is_culib_present()),
            ("cuBLASLt", cudarc::cublaslt::sys::is_culib_present()),
        ]
    };
    let missing: Vec<&str> = found.iter().filter(|(_, ok)| !ok).map(|(n, _)| *n).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(GpuError(format!(
            "CUDA libraries not found: {} (install the CUDA 13.1 NVRTC and cuBLAS packages; see docs/architecture/ACCELERATION.md)",
            missing.join(", ")
        )))
    }
}
