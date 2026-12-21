// SPDX-License-Identifier: Apache-2.0
//! Shared reviewed-memory approval, source membership and verified CAS storage.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_store::manifest::SEGMENT_ROLE;
use noetaryn_store::{Digest, ObjectRef, ObjectStore};
use serde::{Deserialize, Serialize};
use tokio_postgres::GenericClient;

use crate::catalog::{parse_digest, rights::admitted_manifests, integrity::verify_objects, Verification};
use crate::error::CatalogError;

/// Resolve active source references and their cataloged byte lengths. The
/// distinct source roots share one traversal each for membership and rights.
pub(in crate::catalog) async fn active_sources(client: &impl GenericClient, sources: &[MemorySource]) -> Result<BTreeMap<MemorySource, u64>, CatalogError> {
    if sources.is_empty() {
        return Ok(BTreeMap::new());
    }
    let unique: BTreeSet<_> = sources.iter().copied().collect();
    let manifests: Vec<_> = unique.iter().map(|s| s.manifest.to_hex()).collect();
    let objects: Vec<_> = unique.iter().map(|s| s.object.to_hex()).collect();
    let rows = client.query(
        "WITH RECURSIVE requested(root,object) AS (
           SELECT * FROM unnest($1::text[], $2::text[])
         ), tree(root,sha) AS (
           SELECT DISTINCT r.root,r.root FROM requested r JOIN noetaryn.manifest m ON m.sha256=r.root WHERE m.kind='dataset'
           UNION
           SELECT t.root,mo.object_sha256 FROM tree t JOIN noetaryn.manifest_object mo ON mo.manifest_sha256=t.sha
             WHERE mo.role=$3
         )
         SELECT r.root,r.object,m.kind,o.logical_bytes FROM requested r
         JOIN noetaryn.manifest m ON m.sha256=r.root JOIN noetaryn.object o ON o.sha256=r.object
         WHERE (m.kind='dataset' AND EXISTS (
           SELECT 1 FROM tree t JOIN noetaryn.manifest_object mo ON mo.manifest_sha256=t.sha
             WHERE t.root=r.root AND mo.object_sha256=r.object AND mo.role<>$3
         )) OR (m.kind='episode' AND EXISTS (
           SELECT 1 FROM noetaryn.episode_access e WHERE e.manifest_sha256=r.root AND e.record_sha256=r.object AND e.active
         ))",
        &[&manifests, &objects, &SEGMENT_ROLE],
    ).await?;
    let roots: BTreeSet<String> = rows.iter().filter(|r| r.get::<_, &str>(2) == "dataset").map(|r| r.get(0)).collect();
    let admitted = admitted_manifests(client, &roots.into_iter().collect::<Vec<_>>()).await?;
    rows.into_iter().filter(|r| r.get::<_, &str>(2) == "episode" || admitted.contains(r.get::<_, &str>(0)))
        .map(|r| Ok((MemorySource { manifest: parse_digest(r.get(0))?, object: parse_digest(r.get(1))? }, r.get::<_, i64>(3) as u64)))
        .collect()
}

/// An explicit human assessment of a record's support, independent of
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
            .ok_or_else(|| review_error("review status must be supported, uncertain or disputed"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryApproval {
    pub reviewer: String,
    pub evidence: String,
    pub status: ReviewStatus,
    pub retain_until_unix_ms: u64,
}

fn review_error(message: impl Into<String>) -> CatalogError {
    CatalogError::ReviewedMemory(message.into())
}

fn from_millis(ms: u64) -> Result<SystemTime, CatalogError> {
    if ms > noetaryn_store::identity::canonical::MAX_SAFE_INTEGER {
        return Err(review_error("timestamp exceeds canonical integer range"));
    }
    UNIX_EPOCH.checked_add(Duration::from_millis(ms)).ok_or_else(|| review_error("timestamp exceeds system range"))
}

pub(in crate::catalog) fn to_millis(time: SystemTime) -> Result<u64, CatalogError> {
    time.duration_since(UNIX_EPOCH).ok().and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| review_error("timestamp is outside Unix millisecond range"))
}

/// Validate the designated review and observation timestamp before storing a record.
pub(in crate::catalog) fn review_times(approval: &MemoryApproval, observed_ms: u64) -> Result<(SystemTime, SystemTime), CatalogError> {
    let retain_until = from_millis(approval.retain_until_unix_ms)?;
    let observed = from_millis(observed_ms)?;
    let now = SystemTime::now();
    if approval.reviewer.trim().is_empty() || approval.evidence.trim().is_empty() || retain_until <= now {
        return Err(review_error("admission needs a designated reviewer, review evidence and a finite future retention deadline"));
    }
    if observed > now {
        return Err(review_error("observation time is in the future"));
    }
    Ok((observed, retain_until))
}

/// Check all explicitly named sources, reconciling repeated source objects.
pub(in crate::catalog) async fn require_sources(client: &impl GenericClient, sources: &[MemorySource]) -> Result<BTreeMap<MemorySource, u64>, CatalogError> {
    let active = active_sources(client, sources).await?;
    if active.len() != sources.len() {
        return Err(review_error("a named source is absent, ineligible or no longer accessible"));
    }
    Ok(active)
}

/// Verify source CAS bytes and persist a canonical record durably before its
/// publication transaction. The source membership is checked again at commit.
pub(in crate::catalog) async fn store_reviewed_record(client: &impl GenericClient, store: Arc<dyn ObjectStore>,
    sources: &[MemorySource], bytes: Vec<u8>, jobs: usize) -> Result<ObjectRef, CatalogError> {
    let active = require_sources(client, sources).await?;
    let refs: Vec<_> = active.into_iter().map(|(source, bytes)| (source.object, bytes))
        .collect::<BTreeMap<_, _>>().into_iter().collect();
    tokio::task::spawn_blocking(move || -> Result<_, CatalogError> {
        verify_objects(store.as_ref(), &refs, Verification::Full, jobs)?;
        let receipt = store.put_bytes(&bytes)?;
        if receipt.digest != Digest::of(&bytes) || receipt.bytes != bytes.len() as u64 {
            return Err(review_error("stored memory record differs from its canonical bytes"));
        }
        Ok(ObjectRef { role: "record.json".into(), sha256: receipt.digest, bytes: receipt.bytes })
    }).await?
}

pub(in crate::catalog) fn source_refs(manifests: Vec<String>, objects: Vec<String>, count: usize) -> Result<Vec<MemorySource>, CatalogError> {
    if count != manifests.len() || count != objects.len() {
        return Err(review_error("memory source lineage is incomplete"));
    }
    manifests.iter().zip(&objects).map(|(m, o)| Ok(MemorySource {
        manifest: parse_digest(m)?, object: parse_digest(o)?,
    })).collect()
}
