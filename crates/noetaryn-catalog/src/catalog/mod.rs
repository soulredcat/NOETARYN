// SPDX-License-Identifier: Apache-2.0
//! Catalog operations. Ordering rule (storage contract v1): objects are
//! verified durable in the object store first; only then is one PostgreSQL
//! transaction committed that references them. A failure between the two
//! steps leaves unreferenced objects (orphans), never dangling references.

mod episodes;
mod integrity;
mod memory;
mod publish;
mod representations;
mod procedure;
mod reviewed;
mod rights;
mod semantic;
mod session;
mod tombstone;
mod types;

pub(crate) use integrity::*;
pub(crate) use representations::CatalogedObject;
pub(crate) use tombstone::erase_all;
pub use session::Catalog;
pub use tombstone::TombstoneReport;
pub use types::*;
pub use episodes::{EpisodeApproval, EpisodeInfo, EpisodeReceipt, EpisodeScanEntry, EpisodeSearch, EpisodeSearchLimits};
pub use procedure::{ProcedureInfo, ProcedureLookup, ProcedureReceipt, ProcedureScanEntry};
pub use reviewed::{MemoryApproval, ReviewStatus};
pub use reviewed::MemoryApproval as SemanticApproval;
pub use semantic::{SemanticAdmission, SemanticAssociation, SemanticAssociations, SemanticInfo, SemanticPathNode, SemanticReceipt, SemanticRelated, SemanticScanEntry};
