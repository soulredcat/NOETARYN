// SPDX-License-Identifier: Apache-2.0
//! Independently authored episodic, semantic, procedural and working-context evaluation.
//! Private relevance judgments and answer keys stay with the scorer.

mod catalog;
mod exam;
mod frozen;
mod scoring;
mod retention;
mod retention_score;
mod recall;
mod procedure;
mod persistence;
mod semantic;

pub use frozen::FrozenContextSpec;
pub use exam::{MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery};
pub use scoring::{evaluate_memory, MemoryEvaluation};

pub use retention::{RetentionBinding, RetentionClass, RetentionExam, RetentionProtocol, RetentionTask};
pub use retention_score::{evaluate_retention, RetentionEvaluation};

pub use catalog::{evaluate_catalog_memory, CatalogMemoryBinding, CatalogMemoryEvaluation, CatalogMemoryExam, CatalogMemoryRecord};

pub use recall::{CatalogRecallBinding, CatalogRecallExam, evaluate_catalog_recall, CatalogRecallEvaluation};

pub use semantic::{evaluate_semantic_memory, SemanticMemoryEvaluation, SemanticMemoryExam, SemanticMemoryProtocol, SemanticQuery, SemanticQueryClass, SemanticRecallBinding, SemanticRecallExam, SemanticRecallTask, evaluate_semantic_recall, SemanticRecallEvaluation};

pub use procedure::{ProcedureTransferBinding, ProcedureTransferClass, ProcedureTransferExam, ProcedureTransferTask, evaluate_procedure_transfer, ProcedureTransferEvaluation};

pub use persistence::{PersistentRetentionBinding, PersistentRetentionExam, evaluate_persistent_retention, PersistentRetentionEvaluation, RetentionCatalogs, RetentionCatalog};
