// SPDX-License-Identifier: Apache-2.0
//! Frozen retrieval-conditioned recall protocol and private answer judgments.

pub(super) mod context;
mod protocol;
mod score;

pub use protocol::{CatalogRecallBinding, CatalogRecallExam};
pub use score::{evaluate_catalog_recall, CatalogRecallEvaluation};
