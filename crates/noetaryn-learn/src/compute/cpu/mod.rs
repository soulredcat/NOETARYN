// SPDX-License-Identifier: Apache-2.0
//! CPU implementation: dense kernels, thread-parallel helpers and the
//! sequential reference stepper that verifies the CUDA engine.

pub mod kernels;
pub mod parallel;
pub mod reference;
