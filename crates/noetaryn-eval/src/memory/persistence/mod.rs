// SPDX-License-Identifier: Apache-2.0
//! Independent persistent episodic retention under matched catalog growth.

mod protocol;
mod evidence;
mod scoring;
mod stage;

pub use protocol::{PersistentRetentionBinding, PersistentRetentionExam};
pub use scoring::{evaluate_persistent_retention, PersistentRetentionEvaluation};
pub use evidence::{RetentionCatalogs, RetentionCatalog};
