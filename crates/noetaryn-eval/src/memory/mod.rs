// SPDX-License-Identifier: Apache-2.0
//! Independently authored evaluation of episodic ranking and working-context
//! retention. Private relevance judgments and answer keys stay with the scorer.

mod catalog;
mod exam;
mod frozen;
mod scoring;
mod retention;
mod retention_score;
mod recall;
mod recall_context;
mod recall_score;

pub use frozen::FrozenContextSpec;
pub use exam::{MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery};
pub use scoring::{evaluate_memory, MemoryEvaluation};

pub use retention::{RetentionBinding, RetentionClass, RetentionExam, RetentionProtocol, RetentionTask};
pub use retention_score::{evaluate_retention, RetentionEvaluation};

pub use catalog::{evaluate_catalog_memory, CatalogMemoryBinding, CatalogMemoryEvaluation, CatalogMemoryExam, CatalogMemoryRecord};

pub use recall::{CatalogRecallBinding, CatalogRecallExam};
pub use recall_score::{evaluate_catalog_recall, CatalogRecallEvaluation};
