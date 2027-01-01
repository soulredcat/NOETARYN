// SPDX-License-Identifier: Apache-2.0
//! Access to the device: the lock that serializes the tests using it, and
//! whether the CUDA libraries can be loaded.

use super::GpuError;

/// Serializes the tests that use the device. A stream capture in one test
/// must not overlap the module loads, allocations or synchronizations of
/// another in the same process: CUDA invalidates the capture.
#[cfg(test)]
pub(super) fn device_lock() -> std::sync::MutexGuard<'static, ()> {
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

/// Succeeds when the CUDA libraries load and device 0 can be initialized, so
/// a test can skip with the reason on a machine whose libraries exist but
/// whose device does not (issue-cuda-no-device).
#[cfg(test)]
pub(super) fn usable_device() -> Result<(), GpuError> {
    libraries_present()?;
    cudarc::driver::CudaContext::new(0).map(drop).map_err(|e| GpuError(format!("no usable CUDA device: {e}")))
}
