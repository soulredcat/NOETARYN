// SPDX-License-Identifier: Apache-2.0
//! Transactional PostgreSQL catalog (metadata authority) for the NOETARYN
//! storage contract v1. Objects live in an [`noetaryn_store::ObjectStore`];
//! the catalog records them only after they are verified durable there.
//!
//! * [`connection::ConnectionSpec`]: parsed connection settings. Plaintext
//!   connections are allowed only over Unix sockets or loopback addresses.
//! * [`migrations`]: embedded forward-only SQL migrations pinned by SHA-256.
//! * [`catalog::Catalog`]: publication, provenance/rights admission,
//!   reference-integrity verification and orphan reconciliation.
//! * [`backup`]: consistent snapshot backups (`pg_dump --snapshot` plus a
//!   verified object copy) and non-destructive restores.

pub mod backup;
pub mod catalog;
pub mod database;
pub mod error;

pub use catalog::{
    Catalog, CatalogManifest, CatalogStatus, EpisodeApproval, EpisodeInfo, EpisodeReceipt, EpisodeScanEntry, EpisodeSearch, EpisodeSearchLimits, IntegrityReport, ProvenanceRecord, PublishReceipt,
    ProcedureInfo, ProcedureLookup, ProcedureReceipt, ProcedureScanEntry, ReconcileReport, MemoryApproval, ReviewStatus, RightsStatus, SemanticAdmission, SemanticApproval, SemanticAssociation, SemanticAssociations, SemanticInfo,
    SemanticPathNode, SemanticReceipt, SemanticRelated, SemanticScanEntry, TombstoneReport, Verification,
};
pub use database::connection::ConnectionSpec;
pub use error::CatalogError;
