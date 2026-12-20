// SPDX-License-Identifier: Apache-2.0
//! CUDA engineering diagnostics and generated target representations.

mod inputs;
mod run;
#[cfg(test)]
mod tests;

pub(crate) use inputs::CheckMode;
pub(crate) use run::run;
