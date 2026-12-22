// SPDX-License-Identifier: Apache-2.0
//! Owner-approved episodic records, with immutable checkpoint provenance and
//! a separate bounded memory-access decision. No training rights are granted.

mod access;
mod index;
mod registration;
mod search;
mod types;

pub(super) use registration::EpisodeRegistration;
pub use search::{EpisodeScanEntry, EpisodeSearch, EpisodeSearchLimits};
pub use types::*;
