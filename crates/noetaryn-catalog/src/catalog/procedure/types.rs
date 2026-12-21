// SPDX-License-Identifier: Apache-2.0
//! Immutable procedural identities and current review/access metadata.

use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::catalog::ReviewStatus;
use crate::error::CatalogError;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureInfo {
    pub manifest: Digest,
    pub record: Digest,
    pub task: Digest,
    pub scope: Digest,
    pub step_count: usize,
    pub sources: Vec<MemorySource>,
    pub observed_unix_ms: u64,
    pub retain_until_unix_ms: u64,
    pub supersedes: Option<Digest>,
    pub superseded_by: Option<Digest>,
    pub review_status: ReviewStatus,
    pub reviewer: String,
    pub revoked: bool,
    pub retained: bool,
    pub sources_active: bool,
    pub readable: bool,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProcedureReceipt {
    pub procedure: ProcedureInfo,
    pub newly_published: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProcedureScanEntry {
    pub manifest: Digest,
    pub record: Digest,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProcedureLookup {
    pub task: Digest,
    pub scan_limit: u32,
    pub scan_limit_reached: bool,
    pub scanned: usize,
    pub inactive_sources: usize,
    pub attempts: Vec<ProcedureScanEntry>,
    pub procedures: Vec<ProcedureInfo>,
}

pub(super) fn procedure_error(message: impl Into<String>) -> CatalogError {
    CatalogError::Procedure(message.into())
}
