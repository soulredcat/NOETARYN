// SPDX-License-Identifier: Apache-2.0
//! Owner-approved episodic records, with immutable checkpoint provenance and
//! a separate bounded memory-access decision. No training rights are granted.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_cognition::conversation::{inspect_record, RecordSummary};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::retrieval::{LexicalQuery, RetrievalHit, EPISODIC_COMPONENT};
use noetaryn_store::{Digest, Manifest, ManifestKind, ObjectRef, ObjectStore, VerifyOutcome};
use serde::Serialize;
use tokio_postgres::{Row, Transaction};

use crate::error::CatalogError;
use super::{Catalog, Verification};
use super::memory::MemoryRegistration;

const RECORD_ROLE: &str = "conversation.jsonl";
const SUMMARY_ROLE: &str = "summary.json";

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

/// Lexical baseline over a bounded, explicitly reported active subset.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EpisodeSearch {
    pub scan_limit: u32,
    pub scan_limit_reached: bool,
    pub scanned: usize,
    pub access_ended: usize,
    pub hits: Vec<RetrievalHit>,
}

pub(super) struct EpisodeRegistration {
    record: Digest,
    parent: Digest,
    checkpoint: Digest,
    created: SystemTime,
    last_turn: SystemTime,
    retain_until: SystemTime,
    approval: EpisodeApproval,
}

fn episode_error(message: impl Into<String>) -> CatalogError {
    CatalogError::Episode(message.into())
}

fn from_millis(ms: u64) -> Result<SystemTime, CatalogError> {
    UNIX_EPOCH.checked_add(Duration::from_millis(ms)).ok_or_else(|| episode_error("episode timestamp exceeds system range"))
}

fn to_millis(time: SystemTime) -> Result<u64, CatalogError> {
    let duration = time.duration_since(UNIX_EPOCH).map_err(|_| episode_error("episode timestamp precedes Unix epoch"))?;
    u64::try_from(duration.as_millis()).map_err(|_| episode_error("episode timestamp exceeds milliseconds range"))
}

impl EpisodeRegistration {
    pub(super) async fn check_parent(&self, tx: &Transaction<'_>) -> Result<(), CatalogError> {
        let found: bool = tx.query_one(
            "WITH RECURSIVE tree(sha) AS (
               SELECT $1::text UNION SELECT mo.object_sha256 FROM noetaryn.manifest_object mo
               JOIN tree ON tree.sha=mo.manifest_sha256 WHERE mo.role='noetaryn.segment'
             ) SELECT EXISTS (SELECT 1 FROM noetaryn.manifest m WHERE m.sha256=$1 AND m.kind='checkpoint')
                 AND EXISTS (SELECT 1 FROM tree JOIN noetaryn.manifest_object mo ON mo.manifest_sha256=tree.sha
                   WHERE mo.object_sha256=$2 AND mo.role<>'noetaryn.segment')",
            &[&self.parent.to_hex(), &self.checkpoint.to_hex()]).await?.get(0);
        if !found {
            return Err(episode_error("the recorded checkpoint is absent from the declared checkpoint manifest"));
        }
        Ok(())
    }

    /// Called in the same transaction that commits the manifest references.
    /// A repeated registration may verify its original approval, never reset
    /// its retention or revoke an earlier revocation.
    pub(super) async fn record(&self, tx: &Transaction<'_>, manifest: Digest) -> Result<(), CatalogError> {
        let sha = manifest.to_hex();
        let record = self.record.to_hex();
        let parent = self.parent.to_hex();
        let checkpoint = self.checkpoint.to_hex();
        let inserted = tx.execute(
            "INSERT INTO noetaryn.episode (manifest_sha256,record_sha256,checkpoint_manifest_sha256,checkpoint_sha256,
                created_at,last_turn_at,retain_until,reviewer,approval_evidence)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT (manifest_sha256) DO NOTHING",
            &[&sha,&record,&parent,&checkpoint,&self.created,&self.last_turn,&self.retain_until,&self.approval.reviewer,&self.approval.evidence]).await?;
        if inserted == 0 {
            let equal: bool = tx.query_one(
                "SELECT record_sha256=$2 AND checkpoint_manifest_sha256=$3 AND checkpoint_sha256=$4 AND
                        created_at=$5 AND last_turn_at=$6 AND retain_until=$7 AND reviewer=$8 AND approval_evidence=$9
                 FROM noetaryn.episode WHERE manifest_sha256=$1",
                &[&sha,&record,&parent,&checkpoint,&self.created,&self.last_turn,&self.retain_until,&self.approval.reviewer,&self.approval.evidence]).await?.get(0);
            if !equal {
                return Err(episode_error("the episode already has a different immutable approval"));
            }
        }
        Ok(())
    }
}

/// Verification over the opened file precedes durable staging. A changed
/// file between inspection and the put cannot acquire the inspected identity.
fn stage_record(cas: &dyn ObjectStore, path: PathBuf, max_line_bytes: usize) -> Result<(RecordSummary, ObjectRef, ObjectRef), CatalogError> {
    let mut input = BufReader::new(File::open(path)?);
    let summary = inspect_record(&mut input, max_line_bytes)?;
    if !summary.complete_pairs || summary.assistant_turns == 0 || !summary.timestamps_complete || !summary.timestamps_monotonic {
        return Err(episode_error("episode admission needs complete timestamped conversation pairs"));
    }
    input.seek(SeekFrom::Start(0))?;
    let record = cas.put(&mut input)?;
    if record.digest != summary.record_sha256 || record.bytes != summary.record_bytes {
        return Err(episode_error("the record changed after inspection"));
    }
    let summary_bytes = serde_json::to_vec(&summary).map_err(|e| episode_error(e.to_string()))?;
    let receipt = cas.put_bytes(&summary_bytes)?;
    Ok((summary, ObjectRef { role: RECORD_ROLE.into(), sha256: record.digest, bytes: record.bytes },
        ObjectRef { role: SUMMARY_ROLE.into(), sha256: receipt.digest, bytes: receipt.bytes }))
}

const INFO_COLUMNS: &str = "manifest_sha256, record_sha256, checkpoint_manifest_sha256, checkpoint_sha256,
    created_at,last_turn_at,retain_until,reviewer,active,revoked_at IS NOT NULL";

fn info(row: Row) -> Result<EpisodeInfo, CatalogError> {
    let digest = |idx: usize| Digest::parse_hex(row.get::<_, &str>(idx)).map_err(|e| episode_error(e.to_string()));
    Ok(EpisodeInfo { manifest: digest(0)?, record: digest(1)?, checkpoint_manifest: digest(2)?, checkpoint: digest(3)?,
        created_unix_ms: to_millis(row.get(4))?, last_turn_unix_ms: to_millis(row.get(5))?,
        retain_until_unix_ms: to_millis(row.get(6))?, reviewer: row.get(7), active: row.get(8), revoked: row.get(9) })
}

impl Catalog {
    /// Admit an explicitly reviewed private conversation into episodic
    /// storage. The checkpoint parent and record identity are verified in
    /// the publication transaction; approval is distinct from training rights.
    pub async fn register_episode(&mut self, cas: Arc<dyn ObjectStore>, path: PathBuf, parent: Digest,
                                  approval: EpisodeApproval, max_line_bytes: usize, jobs: usize) -> Result<EpisodeReceipt, CatalogError> {
        let retain_until = from_millis(approval.retain_until_unix_ms)?;
        if approval.reviewer.trim().is_empty() || approval.evidence.trim().is_empty() || retain_until <= SystemTime::now() {
            return Err(episode_error("episode admission requires explicit review evidence, a reviewer and a future retention deadline"));
        }
        let store = Arc::clone(&cas);
        let (summary, record, record_summary) = tokio::task::spawn_blocking(move || stage_record(store.as_ref(), path, max_line_bytes)).await??;
        let registration = EpisodeRegistration { record: record.sha256, parent, checkpoint: summary.checkpoint_sha256,
            created: from_millis(summary.created_unix_ms.ok_or_else(|| episode_error("missing episode creation time"))?)?,
            last_turn: from_millis(summary.last_recorded_unix_ms.ok_or_else(|| episode_error("missing episode turn time"))?)?,
            retain_until, approval };
        let attributes = BTreeMap::from([("format".into(), "noetaryn.episode/1".into()),
            ("checkpoint".into(), summary.checkpoint_sha256.to_hex()), ("tokenizer".into(), summary.tokenizer.to_hex())]);
        let summary_digest = record_summary.sha256;
        let encoded = Manifest::new(ManifestKind::Episode, vec![parent], vec![record, record_summary], attributes)?.encode()?;
        let receipt = self.publish_registered(cas, &encoded, Verification::Full, jobs, Some(MemoryRegistration::Episode(&registration))).await?;
        Ok(EpisodeReceipt { episode: self.episode_info(&receipt.manifest).await?, summary: summary_digest,
            newly_published: receipt.newly_published })
    }

    /// Audit metadata survives expiry or revocation; the transcript does not
    /// become available through this metadata operation.
    pub async fn episode_info(&self, manifest: &Digest) -> Result<EpisodeInfo, CatalogError> {
        let query = format!("SELECT {INFO_COLUMNS} FROM noetaryn.episode_access WHERE manifest_sha256=$1");
        let row = self.client.query_opt(&query, &[&manifest.to_hex()]).await?
            .ok_or_else(|| episode_error("unknown approved episode"))?;
        info(row)
    }

    /// A bounded list of currently available episodes ordered by observation.
    pub async fn active_episodes(&self, limit: u32) -> Result<Vec<EpisodeInfo>, CatalogError> {
        if !(1..=10_000).contains(&limit) {
            return Err(episode_error("episode list limit must be in 1..=10000"));
        }
        let query = format!("SELECT {INFO_COLUMNS} FROM noetaryn.episode_access WHERE active ORDER BY created_at,manifest_sha256 LIMIT $1");
        self.client.query(&query, &[&i64::from(limit)]).await?.into_iter().map(info).collect()
    }

    /// Irreversibly withdraw memory access without rewriting or deleting
    /// immutable lineage. A repeat withdrawal is idempotent.
    pub async fn revoke_episode(&mut self, manifest: &Digest, reviewer: &str, evidence: &str) -> Result<bool, CatalogError> {
        if reviewer.trim().is_empty() || evidence.trim().is_empty() {
            return Err(episode_error("episode revocation needs a reviewer and evidence"));
        }
        Ok(self.client.execute("INSERT INTO noetaryn.episode_revocation(manifest_sha256,reviewer,evidence)
            VALUES ($1,$2,$3) ON CONFLICT (manifest_sha256) DO NOTHING", &[&manifest.to_hex(),&reviewer,&evidence]).await? == 1)
    }

    /// Verify a record before opening its contents, and recheck the current
    /// access decision after verification. Only an active episode can open.
    pub async fn open_episode(&self, cas: Arc<dyn ObjectStore>, manifest: &Digest) -> Result<Box<dyn Read + Send>, CatalogError> {
        let entry = self.episode_info(manifest).await?;
        if !entry.active {
            return Err(episode_error("episode access has expired or been revoked"));
        }
        let store = Arc::clone(&cas);
        let digest = entry.record;
        let outcome = tokio::task::spawn_blocking(move || store.verify(&digest)).await??;
        if !matches!(outcome, VerifyOutcome::Valid { .. }) {
            return Err(episode_error("episode record failed integrity verification"));
        }
        if !self.episode_info(manifest).await?.active {
            return Err(episode_error("episode access ended during verification"));
        }
        Ok(cas.open(&digest)?)
    }

    /// CPU lexical retrieval control on the first `scan_limit` active
    /// episodes in observation order. Access is rechecked for returned hits.
    pub async fn search_episodes(&self, cas: Arc<dyn ObjectStore>, query: &str, scan_limit: u32,
                                 top: u32, max_line_bytes: usize) -> Result<EpisodeSearch, CatalogError> {
        if top == 0 || top > scan_limit {
            return Err(episode_error("search top must be positive and at most the scan limit"));
        }
        let query = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT, Representation::Text { text: Cow::Borrowed(query) })?)?;
        let entries = self.active_episodes(scan_limit).await?;
        let scan_limit_reached = entries.len() == scan_limit as usize;
        let mut docs = Vec::with_capacity(entries.len());
        let mut access_ended = 0;
        for entry in entries {
            let reader = match self.open_episode(Arc::clone(&cas), &entry.manifest).await {
                Ok(reader) => reader,
                Err(error) => {
                    if self.episode_info(&entry.manifest).await?.active { return Err(error); }
                    access_ended += 1;
                    continue;
                }
            };
            let scanner = query.clone();
            let manifest = entry.manifest;
            let doc = tokio::task::spawn_blocking(move || scanner.scan(manifest, entry.record, BufReader::new(reader), max_line_bytes)).await??;
            docs.push((manifest, doc));
        }
        let scanned = docs.len();
        let mut active_docs = Vec::with_capacity(scanned);
        for (manifest, doc) in docs {
            if self.episode_info(&manifest).await?.active { active_docs.push(doc); } else { access_ended += 1; }
        }
        let mut hits = Vec::new();
        for hit in query.rank(&active_docs)? {
            if hits.len() == top as usize { break; }
            if self.episode_info(&hit.episode).await?.active {
                hits.push(hit);
            } else {
                access_ended += 1;
            }
        }
        Ok(EpisodeSearch { scan_limit, scan_limit_reached, scanned, access_ended, hits })
    }
}
