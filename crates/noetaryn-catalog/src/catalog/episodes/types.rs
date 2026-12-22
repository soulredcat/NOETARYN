// SPDX-License-Identifier: Apache-2.0
//! Episode approvals, catalog records and admission receipts, with the
//! episodic error and the millisecond timestamps they carry.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_store::Digest;
use serde::Serialize;

use crate::error::CatalogError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeApproval {
    pub reviewer: String,
    pub evidence: String,
    pub retain_until_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EpisodeInfo {
    pub manifest: Digest,
    pub record: Digest,
    pub record_bytes: u64,
    pub checkpoint_manifest: Digest,
    pub checkpoint: Digest,
    pub created_unix_ms: u64,
    pub last_turn_unix_ms: u64,
    pub retain_until_unix_ms: u64,
    pub reviewer: String,
    pub active: bool,
    pub revoked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EpisodeReceipt {
    pub episode: EpisodeInfo,
    pub summary: Digest,
    pub newly_published: bool,
}

pub(super) fn episode_error(message: impl Into<String>) -> CatalogError {
    CatalogError::Episode(message.into())
}

pub(super) fn from_millis(ms: u64) -> Result<SystemTime, CatalogError> {
    UNIX_EPOCH.checked_add(Duration::from_millis(ms)).ok_or_else(|| episode_error("episode timestamp exceeds system range"))
}

pub(super) fn to_millis(time: SystemTime) -> Result<u64, CatalogError> {
    let duration = time.duration_since(UNIX_EPOCH).map_err(|_| episode_error("episode timestamp precedes Unix epoch"))?;
    u64::try_from(duration.as_millis()).map_err(|_| episode_error("episode timestamp exceeds milliseconds range"))
}
