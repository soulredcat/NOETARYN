// SPDX-License-Identifier: Apache-2.0
//! What a conversation draws on: the admitted semantic statements and the
//! exchanges of approved episodes, loaded from the catalog when it starts,
//! ranked for each turn, and framed into the turn with their reviews and
//! the exact value of any arithmetic the turn asks for (BRAIN.md,
//! "Conversation pipeline").

use std::fmt::Write;
use std::io::{self, BufReader, Read};
use std::sync::Arc;

use noetaryn_catalog::Catalog;
use noetaryn_cognition::answer::{arithmetic, exchanges, render, Exchange, ExchangeIndex, Statement, StatementIndex};
use noetaryn_cognition::semantic::SemanticRecord;
use noetaryn_store::ObjectStore;

/// Catalog entries read per page.
const PAGE: u32 = 1000;
/// Approved episodes indexed, oldest first: the catalog's listing bound.
const MAX_EPISODES: u32 = 10_000;
const MAX_LINE_BYTES: usize = 1 << 20;
/// Longest excerpt of an earlier turn framed into a new one, in bytes.
const EXCERPT_BYTES: usize = 320;

pub struct Memory {
    pub index: StatementIndex,
    pub exchanges: ExchangeIndex,
    /// Statements framed into each turn.
    pub top: usize,
}

impl Memory {
    /// The statements ranked first for `query`.
    pub fn retrieve(&self, query: &str) -> Vec<&Statement> {
        self.index.search(query, self.top).into_iter().map(|(s, _)| s).collect()
    }

    /// The earlier exchange ranked first for `query`.
    pub fn recall(&self, query: &str) -> Option<&Exchange> {
        self.exchanges.search(query, 1).first().map(|(e, _)| *e)
    }

    /// Every active, readable and current statement of the catalog.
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
                index.insert(Statement { manifest: info.manifest, status: info.review_status, subject: record.subject, relation: record.relation, object: record.object });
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

/// At most `EXCERPT_BYTES` of `text`, cut at a character boundary.
fn excerpt(text: &str) -> &str {
    let mut end = text.len().min(EXCERPT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// The user's turn as the model reads it: the retrieved statements with
/// their reviews, the earlier exchange it recalls and the exact value of
/// its arithmetic, then the question.
pub fn frame(question: &str, retrieved: &[&Statement], recalled: Option<&Exchange>) -> String {
    let exact = arithmetic(question).and_then(|a| a.value.ok());
    if retrieved.is_empty() && recalled.is_none() && exact.is_none() {
        return question.to_owned();
    }
    let mut text = String::from("Memory:\n");
    for s in retrieved {
        let _ = writeln!(text, "{} (review={})", s.text(), s.status.as_str());
    }
    if let Some(e) = recalled {
        let _ = writeln!(text, "Earlier conversation:\nUser: {}\nAssistant: {}", excerpt(&e.user), excerpt(&e.assistant));
    }
    if let Some(v) = exact {
        let _ = writeln!(text, "Exact value: {}", render(&v));
    }
    text.push_str("Question:\n");
    text.push_str(question);
    text
}
