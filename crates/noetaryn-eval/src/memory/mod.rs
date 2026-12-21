// SPDX-License-Identifier: Apache-2.0
//! Independently authored, bounded evaluation of the episodic retrieval
//! ranking control. Query relevance judgments never enter the retriever.

mod exam;
mod scoring;

pub use exam::{MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery};
pub use scoring::{evaluate_memory, MemoryEvaluation};
