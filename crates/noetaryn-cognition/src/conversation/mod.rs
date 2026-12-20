// SPDX-License-Identifier: Apache-2.0
//! Versioned local conversation records and verified streaming inspection.

mod inspect;
mod types;

pub use inspect::{inspect_record, visit_record, RecordSummary};
pub use types::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
