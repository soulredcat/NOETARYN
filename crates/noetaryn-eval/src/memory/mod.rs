// SPDX-License-Identifier: Apache-2.0
//! Independently authored evaluation of episodic ranking and working-context
//! retention. Private relevance judgments and answer keys stay with the scorer.

mod catalog;
mod exam;
mod scoring;
mod retention;
mod retention_score;

pub use exam::{MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery};
pub use scoring::{evaluate_memory, MemoryEvaluation};

pub use retention::{RetentionBinding, RetentionClass, RetentionExam, RetentionProtocol, RetentionTask};
pub use retention_score::{evaluate_retention, RetentionEvaluation};

pub use catalog::{evaluate_catalog_memory, CatalogMemoryBinding, CatalogMemoryEvaluation, CatalogMemoryExam, CatalogMemoryRecord};
