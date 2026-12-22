// SPDX-License-Identifier: Apache-2.0
//! [`GpuError`], the error of every CUDA operation: built from any driver
//! or library error and convertible to an I/O error.

use std::fmt;
use std::io;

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

pub(super) fn err(e: impl fmt::Debug) -> GpuError {
    GpuError(format!("{e:?}"))
}
