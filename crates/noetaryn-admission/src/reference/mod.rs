// SPDX-License-Identifier: Apache-2.0
//! NOETARYN's own reference language model (ADR-027, ADR-038): exact word
//! counts in fixed hashed tables, the calibrated thresholds of a policy, and
//! the model's stored form.

mod codec;
mod counts;
mod model;

pub use model::{Calibration, Reference, Sample};
pub(crate) use counts::{lm_token, START};
