// SPDX-License-Identifier: Apache-2.0
//! Bounded lexical retrieval with verified scan identities and logical cost.

use std::borrow::Cow;
use std::io::{BufReader, Read};
use std::sync::Arc;

use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::retrieval::{LexicalQuery, RetrievalHit, EPISODIC_COMPONENT};
use noetaryn_store::{Digest, ObjectStore};
use serde::Serialize;

use crate::catalog::Catalog;
use crate::error::CatalogError;

use super::episode_error;

#[derive(Debug, Clone, Copy)]
pub struct EpisodeSearchLimits {
    pub scan_limit: u32,
    pub top: u32,
    pub max_line_bytes: usize,
    pub max_scan_bytes: Option<u64>,
}

/// The exact cataloged object selected for one scan attempt. The record
/// identity and size stay available even if access ends before ranking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EpisodeScanEntry {
    pub manifest: Digest,
    pub record: Digest,
    pub bytes: u64,
    pub scanned: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EpisodeSearch {
    pub scan_limit: u32,
    pub scan_limit_reached: bool,
    pub max_scan_bytes: Option<u64>,
    pub byte_limit_reached: bool,
    pub reserved_bytes: u64,
    pub scanned_bytes: u64,
    pub scanned: usize,
    pub attempts: Vec<EpisodeScanEntry>,
    pub access_ended: usize,
    pub hits: Vec<RetrievalHit>,
}

impl Catalog {
    /// The original count-bounded interface for operator callers.
    pub async fn search_episodes(&self, cas: Arc<dyn ObjectStore>, query: &str, scan_limit: u32,
                                 top: u32, max_line_bytes: usize) -> Result<EpisodeSearch, CatalogError> {
        self.search_episodes_bounded(cas, query, EpisodeSearchLimits {
            scan_limit, top, max_line_bytes, max_scan_bytes: None,
        }).await
    }

    /// CPU lexical retrieval on the first active episodes in observation
    /// order. The optional byte budget reserves each cataloged logical
    /// record's size before opening it, even if access ends during the attempt.
    /// The result binds every attempt to its exact manifest and record.
    pub async fn search_episodes_bounded(&self, cas: Arc<dyn ObjectStore>, query: &str,
                                         limits: EpisodeSearchLimits) -> Result<EpisodeSearch, CatalogError> {
        let EpisodeSearchLimits { scan_limit, top, max_line_bytes, max_scan_bytes } = limits;
        if top == 0 || top > scan_limit || max_scan_bytes == Some(0) || max_line_bytes == 0 {
            return Err(episode_error("search requires positive line and output limits, and a positive byte ceiling when specified"));
        }
        let query = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT, Representation::Text { text: Cow::Borrowed(query) })?)?;
        let entries = self.active_episodes(scan_limit).await?;
        let scan_limit_reached = entries.len() == scan_limit as usize;
        let mut docs = Vec::with_capacity(entries.len());
        let mut attempts = Vec::with_capacity(entries.len());
        let mut reserved_bytes = 0u64;
        let mut scanned_bytes = 0u64;
        let mut byte_limit_reached = false;
        let mut access_ended = 0;
        for entry in entries {
            let Some(next_bytes) = reserved_bytes.checked_add(entry.record_bytes)
                .filter(|bytes| *bytes <= max_scan_bytes.unwrap_or(u64::MAX)) else {
                if max_scan_bytes.is_none() {
                    return Err(episode_error("episode scan byte accounting overflows"));
                }
                byte_limit_reached = true;
                break;
            };
            reserved_bytes = next_bytes;
            let mut attempt = EpisodeScanEntry { manifest: entry.manifest, record: entry.record,
                bytes: entry.record_bytes, scanned: false };
            let reader = match self.open_episode(Arc::clone(&cas), &entry.manifest).await {
                Ok(reader) => reader,
                Err(error) => {
                    if self.episode_info(&entry.manifest).await?.active {
                        return Err(error);
                    }
                    access_ended += 1;
                    attempts.push(attempt);
                    continue;
                }
            };
            let scanner = query.clone();
            let manifest = entry.manifest;
            let doc = tokio::task::spawn_blocking(move || {
                let bounded = reader.take(entry.record_bytes + 1);
                scanner.scan(manifest, entry.record, BufReader::new(bounded), max_line_bytes)
            }).await??;
            scanned_bytes += attempt.bytes;
            attempt.scanned = true;
            attempts.push(attempt);
            docs.push((manifest, doc));
        }
        let scanned = docs.len();
        let mut active_docs = Vec::with_capacity(scanned);
        for (manifest, doc) in docs {
            if self.episode_info(&manifest).await?.active {
                active_docs.push(doc);
            } else {
                access_ended += 1;
            }
        }
        let mut hits = Vec::new();
        for hit in query.rank(&active_docs)? {
            if hits.len() == top as usize {
                break;
            }
            if self.episode_info(&hit.episode).await?.active {
                hits.push(hit);
            } else {
                access_ended += 1;
            }
        }
        Ok(EpisodeSearch { scan_limit, scan_limit_reached, max_scan_bytes, byte_limit_reached,
            reserved_bytes, scanned_bytes, scanned, attempts, access_ended, hits })
    }
}
