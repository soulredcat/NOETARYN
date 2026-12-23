// SPDX-License-Identifier: Apache-2.0
//! What a conversation draws on: the admitted semantic statements and the
//! exchanges of approved episodes, loaded from the catalog when it starts,
//! and ranked for each turn (BRAIN.md, "Conversation pipeline"); the
//! framing of a turn is the library's, shared with the evaluator.

use std::io::{self, BufReader, Read};
use std::sync::Arc;

use noetaryn_catalog::Catalog;
use noetaryn_cognition::answer::{exchanges, retrieve, Exchange, ExchangeIndex, Statement, StatementIndex};
use noetaryn_cognition::semantic::SemanticRecord;
use noetaryn_store::ObjectStore;

/// Catalog entries read per page.
const PAGE: u32 = 1000;
/// Approved episodes indexed, oldest first: the catalog's listing bound.
const MAX_EPISODES: u32 = 10_000;
const MAX_LINE_BYTES: usize = 1 << 20;

pub struct Memory {
    pub index: StatementIndex,
    pub exchanges: ExchangeIndex,
    /// Statements framed into each turn.
    pub top: usize,
}

impl Memory {
    /// The statements framed for `question`, which follows `previous`,
    /// among those that hold at `at` (Unix milliseconds).
    pub fn retrieve(&self, question: &str, previous: Option<&str>, at: i64) -> Vec<&Statement> {
        retrieve(&self.index, question, previous, self.top, at)
    }

    /// The earlier exchange ranked first for `query`.
    pub fn recall(&self, query: &str) -> Option<&Exchange> {
        self.exchanges.search(query, 1).first().map(|(e, _)| *e)
    }

    /// Every active, readable statement of the catalog that no later claim
    /// supersedes, with the validity its record states.
    pub async fn load(catalog: &mut Catalog, cas: Arc<dyn ObjectStore>, top: usize) -> io::Result<Self> {
        let mut index = StatementIndex::default();
        let mut after = None;
        loop {
            let page = catalog.semantic_inventory(after, PAGE).await.map_err(io::Error::other)?;
            let Some(last) = page.last() else { break };
            after = Some(last.manifest);
            for info in page.into_iter().filter(|i| i.active && i.readable && i.superseded_by.is_none()) {
                let bytes = catalog.read_semantic(Arc::clone(&cas), &info.manifest).await.map_err(io::Error::other)?;
                let record = SemanticRecord::parse(&bytes)?;
                let validity = record.validity()?;
                index.insert(Statement { manifest: info.manifest, status: info.review_status, subject: record.subject, relation: record.relation, object: record.object, validity });
            }
        }
        let mut recalled = ExchangeIndex::default();
        for info in catalog.active_episodes(MAX_EPISODES).await.map_err(io::Error::other)? {
            let reader = match catalog.open_episode(Arc::clone(&cas), &info.manifest).await {
                Ok(reader) => reader,
                Err(e) if catalog.episode_info(&info.manifest).await.map_err(io::Error::other)?.active => return Err(io::Error::other(e)),
                Err(_) => continue,
            };
            let found = tokio::task::spawn_blocking(move || {
                exchanges(info.manifest, info.record, BufReader::new(reader.take(info.record_bytes + 1)), MAX_LINE_BYTES)
            }).await.map_err(io::Error::other)??;
            found.into_iter().for_each(|e| recalled.insert(e));
        }
        Ok(Self { index, exchanges: recalled, top })
    }
}
