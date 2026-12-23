// SPDX-License-Identifier: Apache-2.0
//! Facts taught during a conversation (BRAIN.md, "Conversation pipeline",
//! step 6). A line `/learn subject | relation | object` registers the
//! conversation recorded so far as an episode and the fact as a semantic
//! record citing it. The admission engine decides the record inside the
//! catalog's transaction: a duplicate is rejected and a conflict with an
//! active claim refused, each with the reason. An approved record joins the
//! memory at once, so the next turn can retrieve it without retraining.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, ConnectionSpec, EpisodeApproval, SemanticApproval, Verification};
use noetaryn_cognition::answer::Statement;
use noetaryn_cognition::reviewed::{MemorySource, ReviewStatus};
use noetaryn_cognition::semantic::{SemanticRecord, SEMANTIC_FORMAT};
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_verify::time::Interval;
use tokio::runtime::Runtime;

use super::unix_ms;

/// The command that teaches a fact.
pub const LEARN: &str = "/learn";
/// Longest conversation line read while registering an episode.
const MAX_LINE_BYTES: usize = 1 << 20;
const DAY_MS: u64 = 86_400_000;

/// The subject, relation and object of a `/learn` line, or `None` for any
/// other line.
pub fn taught(line: &str) -> Option<Result<[&str; 3], &'static str>> {
    let rest = line.strip_prefix(LEARN)?;
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
    Some(match parts.as_slice() {
        [s, r, o] if !s.is_empty() && !r.is_empty() && !o.is_empty() => Ok([s, r, o]),
        _ => Err("write /learn subject | relation | object"),
    })
}

pub struct Learner {
    runtime: Runtime,
    catalog: Catalog,
    cas: Arc<LocalCas>,
    /// The published checkpoint manifest the episodes descend from.
    parent: Digest,
    reviewer: String,
    /// One deadline for the session, so every registration of the growing
    /// conversation carries the same immutable approval.
    retain_until_unix_ms: u64,
    record: PathBuf,
}

impl Learner {
    /// Opens the catalog for writing and publishes the checkpoint's manifest
    /// (once: publication is idempotent).
    pub fn open(spec: &ConnectionSpec, cas: Arc<LocalCas>, checkpoint: &Path, reviewer: &str, retain_days: u64, record: PathBuf) -> io::Result<Self> {
        if reviewer.trim().is_empty() || retain_days == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "learning needs a reviewer and a retention of at least one day"));
        }
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let object = cas.put(&mut File::open(checkpoint)?).map_err(io::Error::other)?;
        let manifest = Manifest::new(ManifestKind::Checkpoint, vec![], vec![ObjectRef { role: "checkpoint.safetensors".into(),
            sha256: object.digest, bytes: object.bytes }], BTreeMap::new()).and_then(|m| m.encode()).map_err(io::Error::other)?;
        let catalog = runtime.block_on(async {
            let mut catalog = Catalog::open(spec).await.map_err(io::Error::other)?;
            catalog.publish(cas.clone(), &manifest, Verification::Full, 2).await.map_err(io::Error::other)?;
            Ok::<_, io::Error>(catalog)
        })?;
        let retain_until_unix_ms = unix_ms()? + retain_days * DAY_MS;
        Ok(Self { runtime, catalog, cas, parent: manifest.digest, reviewer: reviewer.to_owned(), retain_until_unix_ms, record })
    }

    /// Registers the conversation so far and the taught fact, which the
    /// admission engine approved.
    pub fn learn(&mut self, line: &str, [subject, relation, object]: [&str; 3]) -> io::Result<Statement> {
        let (now, retain_until_unix_ms) = (unix_ms()?, self.retain_until_unix_ms);
        let claim_path = self.record.with_extension("learn.json");
        let (cas, record) = (self.cas.clone(), self.record.clone());
        let (parent, reviewer) = (self.parent, self.reviewer.clone());
        let catalog = &mut self.catalog;
        let receipt = self.runtime.block_on(async {
            let approval = EpisodeApproval { reviewer: reviewer.clone(), evidence: "a conversation in which facts were taught".into(), retain_until_unix_ms };
            let episode = catalog.register_episode(cas.clone(), record, parent, approval, MAX_LINE_BYTES, 2).await.map_err(io::Error::other)?.episode;
            let claim = SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1, subject: subject.into(), relation: relation.into(),
                object: object.into(), context: "taught in conversation".into(), observed_unix_ms: now, valid_from_unix_ms: None,
                valid_until_unix_ms: None, sources: vec![MemorySource { manifest: episode.manifest, object: episode.record }], supersedes: None };
            let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&claim_path)?;
            file.write_all(&claim.canonical_bytes()?)?;
            drop(file);
            let approval = SemanticApproval { reviewer, evidence: format!("taught in conversation episode {}: {line}", episode.manifest.to_hex()),
                status: ReviewStatus::Supported, retain_until_unix_ms };
            let result = catalog.register_semantic(cas, claim_path.clone(), approval, 2).await.map_err(io::Error::other);
            fs::remove_file(&claim_path)?;
            result
        })?;
        let claim = receipt.claim;
        if !claim.active {
            return Err(io::Error::other("the fact was registered but is not active"));
        }
        // Taught without bounds, the fact holds at every time.
        Ok(Statement { manifest: claim.manifest, status: claim.review_status, subject: subject.into(), relation: relation.into(), object: object.into(), validity: Interval::ALWAYS })
    }
}
