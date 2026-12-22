// SPDX-License-Identifier: Apache-2.0
//! Review metadata and bounded semantic access results.

use noetaryn_admission::Verdict;
use noetaryn_cognition::semantic::SemanticSource;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::error::CatalogError;
use crate::catalog::reviewed::ReviewStatus;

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

/// The knowledge admission engine's decision on a claim: the policy's
/// identity, the verdict and the active claims it conflicts with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticAdmission {
    pub policy: Digest,
    pub verdict: Verdict,
    pub conflicts: Vec<Digest>,
}

/// A registration's result; `admission` is absent only for claims
/// registered before memory admission (schema 7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticReceipt {
    pub claim: SemanticInfo,
    pub admission: Option<SemanticAdmission>,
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
