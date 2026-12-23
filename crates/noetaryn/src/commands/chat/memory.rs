// SPDX-License-Identifier: Apache-2.0
//! The admitted semantic statements a conversation draws on: loaded from
//! the catalog when it starts, ranked for each turn, and framed into the
//! turn with their reviews and the exact value of any arithmetic the turn
//! asks for (BRAIN.md, "Conversation pipeline").

use std::fmt::Write;
use std::io;
use std::sync::Arc;

use noetaryn_catalog::Catalog;
use noetaryn_cognition::answer::{arithmetic, render, Statement, StatementIndex};
use noetaryn_cognition::semantic::SemanticRecord;
use noetaryn_store::ObjectStore;

/// Catalog entries read per page.
const PAGE: u32 = 1000;

pub struct Memory {
    pub index: StatementIndex,
    /// Statements framed into each turn.
    pub top: usize,
}

impl Memory {
    /// The statements ranked first for `query`.
    pub fn retrieve(&self, query: &str) -> Vec<&Statement> {
        self.index.search(query, self.top).into_iter().map(|(s, _)| s).collect()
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
        Ok(Self { index, top })
    }
}

/// The user's turn as the model reads it: the retrieved statements with
/// their reviews and the exact value of its arithmetic, then the question.
pub fn frame(question: &str, retrieved: &[&Statement]) -> String {
    let exact = arithmetic(question).and_then(|a| a.value.ok());
    if retrieved.is_empty() && exact.is_none() {
        return question.to_owned();
    }
    let mut text = String::from("Memory:\n");
    for s in retrieved {
        let _ = writeln!(text, "{} (review={})", s.text(), s.status.as_str());
    }
    if let Some(v) = exact {
        let _ = writeln!(text, "Exact value: {}", render(&v));
    }
    text.push_str("Question:\n");
    text.push_str(question);
    text
}
