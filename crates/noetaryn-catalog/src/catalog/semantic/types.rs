// SPDX-License-Identifier: Apache-2.0
//! Review metadata and bounded semantic access results.

use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_cognition::semantic::SemanticSource;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::error::CatalogError;

/// An explicit human assessment of a statement's support, independent of
/// permission to retain it. Verification by a cognitive mechanism is future work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStatus {
    Supported,
    Uncertain,
    Disputed,
}

impl ReviewStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Uncertain => "uncertain",
            Self::Disputed => "disputed",
        }
    }
}

impl FromStr for ReviewStatus {
    type Err = CatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Self::Supported, Self::Uncertain, Self::Disputed].into_iter().find(|v| v.as_str() == s)
            .ok_or_else(|| semantic_error("review status must be supported, uncertain or disputed"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticApproval {
    pub reviewer: String,
    pub evidence: String,
    pub status: ReviewStatus,
    pub retain_until_unix_ms: u64,
}

/// Identity and review metadata without the record's text. A superseded
/// statement can remain readable for explicit historical inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticInfo {
    pub manifest: Digest,
    pub record: Digest,
    pub subject: Digest,
    pub relation: Digest,
    pub object: Digest,
    pub scope: Digest,
    pub sources: Vec<SemanticSource>,
    pub observed_unix_ms: u64,
    pub valid_from_unix_ms: Option<u64>,
    pub valid_until_unix_ms: Option<u64>,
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
pub struct SemanticReceipt {
    pub claim: SemanticInfo,
    pub newly_published: bool,
}

/// A claim examined under the bounded relationship scan, including a claim
/// excluded because its source access has ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticScanEntry {
    pub manifest: Digest,
    pub record: Digest,
    pub depth: u32,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticRelated {
    pub concept: Digest,
    pub scan_limit: u32,
    pub scan_limit_reached: bool,
    pub scanned: usize,
    pub inactive_sources: usize,
    pub attempts: Vec<SemanticScanEntry>,
    pub claims: Vec<SemanticInfo>,
}

/// A concept reached through an explicit recorded relationship. The root
/// has no predecessor; every other entry identifies its discovery edge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticPathNode {
    pub concept: Digest,
    pub depth: u32,
    pub from_concept: Option<Digest>,
    pub via_claim: Option<Digest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticAssociation {
    pub depth: u32,
    pub from_concept: Digest,
    pub claim: SemanticInfo,
}

/// Deterministic traversal of existing reviewed statements under fixed
/// depth and scan ceilings. The results contain discovery paths and claims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticAssociations {
    pub concept: Digest,
    pub depth_limit: u32,
    pub scan_limit: u32,
    pub depth_budget_exhausted: bool,
    pub scan_budget_exhausted: bool,
    pub scanned: usize,
    pub inactive_sources: usize,
    pub attempts: Vec<SemanticScanEntry>,
    pub nodes: Vec<SemanticPathNode>,
    pub associations: Vec<SemanticAssociation>,
}

pub(super) fn semantic_error(message: impl Into<String>) -> CatalogError {
    CatalogError::Semantic(message.into())
}

pub(super) fn from_millis(ms: u64) -> Result<SystemTime, CatalogError> {
    if ms > noetaryn_store::identity::canonical::MAX_SAFE_INTEGER {
        return Err(semantic_error("timestamp exceeds canonical integer range"));
    }
    UNIX_EPOCH.checked_add(Duration::from_millis(ms)).ok_or_else(|| semantic_error("timestamp exceeds system range"))
}

pub(super) fn to_millis(time: SystemTime) -> Result<u64, CatalogError> {
    time.duration_since(UNIX_EPOCH).ok().and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| semantic_error("timestamp is outside Unix millisecond range"))
}
