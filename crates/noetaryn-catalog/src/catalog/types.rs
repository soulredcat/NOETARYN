// SPDX-License-Identifier: Apache-2.0
//! Verification levels, rights states, records, receipts and reports.

use std::time::SystemTime;

use noetaryn_store::{
    Digest, ManifestKind,
};

use crate::error::{bad_row, CatalogError};

/// How publication checks the referenced objects before committing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verification {
    /// Re-hash every referenced object (default; detects silent corruption).
    Full,
    /// Check presence and exact size only, for objects this process has just
    /// ingested (their digest was computed while writing them).
    PresenceAndSize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightsStatus {
    Quarantine,
    Approved,
    Rejected,
    Withdrawn,
}

impl RightsStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quarantine => "quarantine",
            Self::Approved => "approved",
            Self::Rejected => "rejected",
            Self::Withdrawn => "withdrawn",
        }
    }
}

impl std::str::FromStr for RightsStatus {
    type Err = CatalogError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Self::Quarantine, Self::Approved, Self::Rejected, Self::Withdrawn]
            .into_iter()
            .find(|r| r.as_str() == s)
            .ok_or_else(|| CatalogError::Config(format!("unknown rights status {s:?}")))
    }
}

#[derive(Debug, Clone)]
pub struct ProvenanceRecord {
    pub object: Digest,
    pub source_id: String,
    pub acquired_at: SystemTime,
    pub rights_status: RightsStatus,
    pub rights_evidence: String,
    pub transform_version: String,
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishReceipt {
    pub manifest: Digest,
    /// False when the manifest was already cataloged (idempotent re-publish).
    pub newly_published: bool,
    pub object_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogManifest {
    pub digest: Digest,
    pub kind: ManifestKind,
    pub format_version: u32,
    pub parents: Vec<Digest>,
    /// (ordinal order) role and object digest.
    pub objects: Vec<(String, Digest)>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct CatalogStatus {
    pub schema_version: u32,
    pub objects: u64,
    pub object_bytes: u64,
    pub manifests: u64,
    pub publications: u64,
}

pub(super) const SAMPLE_LIMIT: usize = 20;

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct IntegrityReport {
    pub checked: u64,
    pub bytes: u64,
    pub missing: u64,
    pub corrupt: u64,
    pub size_mismatch: u64,
    /// Tombstoned objects whose copies are erased, as they must be.
    pub tombstoned: u64,
    /// Tombstoned objects that still have a copy in the store (an erasure
    /// was interrupted; reconciliation finishes it).
    pub tombstoned_present: u64,
    pub samples: Vec<String>,
}

impl IntegrityReport {
    pub fn is_clean(&self) -> bool {
        self.missing == 0 && self.corrupt == 0 && self.size_mismatch == 0 && self.tombstoned_present == 0
    }

    pub(super) fn note(&mut self, what: String) {
        if self.samples.len() < SAMPLE_LIMIT {
            self.samples.push(what);
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ReconcileReport {
    pub scanned: u64,
    pub orphans: u64,
    pub orphan_bytes: u64,
    /// Unreferenced objects younger than the grace period (likely in flight).
    pub recent_unreferenced: u64,
    /// Files of tombstoned objects found in the store and erased.
    pub tombstoned_erased: u64,
    pub strays: u64,
    pub samples: Vec<String>,
}

pub(super) fn parse_digest(s: &str) -> Result<Digest, CatalogError> {
    Digest::parse_hex(s).map_err(|e| bad_row(format!("{s:?}: {e}")))
}

pub(super) fn hexes(ds: &[Digest]) -> Vec<String> {
    ds.iter().map(Digest::to_hex).collect()
}

pub(super) fn to_i64(v: u64) -> Result<i64, CatalogError> {
    i64::try_from(v).map_err(|_| bad_row(format!("{v} exceeds bigint")))
}
