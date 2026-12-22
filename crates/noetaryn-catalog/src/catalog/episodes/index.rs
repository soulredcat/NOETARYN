// SPDX-License-Identifier: Apache-2.0
//! The derived lexical index of active episodes. It is built from the
//! catalog, held by the caller in memory and never stored, so the catalog
//! stays the one authority. Access is checked again whenever the index is
//! read: a revoked or expired episode is never returned, and pruning removes
//! every posting it contributed.

use std::borrow::Cow;
use std::io::{BufReader, Read};
use std::sync::Arc;

use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::retrieval::{LexicalIndex, LexicalQuery, RetrievalHit, EPISODIC_COMPONENT};
use noetaryn_store::ObjectStore;

use crate::catalog::Catalog;
use crate::error::CatalogError;

impl Catalog {
    /// The index of the first `limit` active episodes in observation order,
    /// each record verified as a scan verifies it. An episode whose access
    /// ends during the build is left out.
    pub async fn episode_index(&self, cas: Arc<dyn ObjectStore>, limit: u32, max_line_bytes: usize) -> Result<LexicalIndex, CatalogError> {
        let mut index = LexicalIndex::default();
        for entry in self.active_episodes(limit).await? {
            let reader = match self.open_episode(Arc::clone(&cas), &entry.manifest).await {
                Ok(reader) => reader,
                Err(error) if self.episode_info(&entry.manifest).await?.active => return Err(error),
                Err(_) => continue,
            };
            index = tokio::task::spawn_blocking(move || {
                let bounded = BufReader::new(reader.take(entry.record_bytes + 1));
                index.insert(entry.manifest, entry.record, bounded, max_line_bytes).map(|()| index)
            })
            .await??;
        }
        self.prune_episode_index(&mut index).await?;
        Ok(index)
    }

    /// Remove every episode whose access has ended; returns how many.
    pub async fn prune_episode_index(&self, index: &mut LexicalIndex) -> Result<usize, CatalogError> {
        let mut ended = Vec::new();
        for episode in index.episodes() {
            if !self.episode_info(episode).await?.active {
                ended.push(*episode);
            }
        }
        for episode in &ended {
            index.remove(episode);
        }
        Ok(ended.len())
    }

    /// The `top` best active episodes for `query` in the index; an episode
    /// whose access has ended is skipped even before it is pruned.
    pub async fn search_episode_index(&self, index: &LexicalIndex, query: &str, top: usize) -> Result<Vec<RetrievalHit>, CatalogError> {
        let query = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT, Representation::Text { text: Cow::Borrowed(query) })?)?;
        let mut hits = Vec::new();
        for hit in index.search(&query) {
            if hits.len() == top {
                break;
            }
            if self.episode_info(&hit.episode).await?.active {
                hits.push(hit);
            }
        }
        Ok(hits)
    }
}
