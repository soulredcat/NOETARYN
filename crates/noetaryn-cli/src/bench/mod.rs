// SPDX-License-Identifier: Apache-2.0
//! `bench`: throughput measurements for experiment E001. Every number in the
//! report is measured on the given machine and filesystem; nothing is
//! extrapolated. Inputs are deterministic synthetic streams (SplitMix64), so
//! runs are reproducible and never touch research data.

mod command;
mod host;
mod meter;
mod phases;

use host::*;
use meter::*;
use phases::*;

pub use command::*;
