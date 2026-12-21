// SPDX-License-Identifier: Apache-2.0
//! Native memory routing, exact retrieval trace and current access checks.

use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, EpisodeInfo, EpisodeSearch, EpisodeSearchLimits, ProcedureInfo, ProcedureLookup,
    SemanticAssociations, SemanticInfo, SemanticRelated};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::procedure::PROCEDURAL_COMPONENT;
use noetaryn_cognition::semantic::{concept_identity, SEMANTIC_COMPONENT};
use noetaryn_store::ObjectStore;
use noetaryn_tokenizer::bpe::Bpe;
use serde::Serialize;

use super::args::RecallSource;
use super::{episodic, reviewed};

#[derive(Debug, Serialize)]
#[serde(tag = "mode", content = "result", rename_all = "snake_case")]
pub(super) enum RetrievalTrace {
    Episodic(EpisodeSearch),
    Semantic(SemanticRelated),
    Associative(SemanticAssociations),
    Procedural(ProcedureLookup),
}

/// Only identities and current metadata leave memory assembly, while the
/// exact reviewed content is supplied in the prepared language prompt.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", content = "metadata", rename_all = "snake_case")]
pub(super) enum IncludedMemory {
    Episode(EpisodeInfo),
    Semantic(SemanticInfo),
    Procedure(ProcedureInfo),
}

impl IncludedMemory {
    pub async fn recheck(&self, catalog: &mut Catalog) -> io::Result<()> {
        let unchanged = match self {
            Self::Episode(entry) => entry.active && catalog.episode_info(&entry.manifest).await.map_err(io::Error::other)? == *entry,
            Self::Semantic(entry) => entry.active && catalog.semantic_info(&entry.manifest).await.map_err(io::Error::other)? == *entry,
            Self::Procedure(entry) => entry.active && catalog.procedure_info(&entry.manifest).await.map_err(io::Error::other)? == *entry,
        };
        if unchanged { Ok(()) } else { Err(invalid("included memory changed or lost access")) }
    }
}

#[derive(Debug, Default, Serialize)]
pub(super) struct ContextReport {
    pub considered_records: u64,
    pub considered_bytes: u64,
    pub included_bytes: u64,
    pub byte_limit_reached: bool,
    pub token_limit_reached: bool,
    pub preparation_seconds: f64,
}

#[derive(Debug)]
pub(super) struct PreparedRecall {
    pub prompt: Vec<u32>,
    pub memory: Vec<IncludedMemory>,
    pub trace: RetrievalTrace,
    pub context: ContextReport,
    pub retrieval_seconds: f64,
}

impl PreparedRecall {
    pub async fn recheck(&self, catalog: &mut Catalog) -> io::Result<()> {
        for entry in &self.memory {
            entry.recheck(catalog).await?;
        }
        Ok(())
    }
}

pub(super) struct RecallContext<'a> {
    pub bpe: &'a Bpe,
    pub capacity: usize,
    pub max_new: usize,
    pub max_memory_bytes: u64,
    pub question: &'a str,
}

pub(super) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn concept_message<'a>(component: &'a str, concept: &str) -> io::Result<CognitiveMessage<'a>> {
    CognitiveMessage::new(component, Representation::Concept { identity: concept_identity(concept)? })
}

impl RecallContext<'_> {
    pub async fn prepare(&self, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>, source: &RecallSource) -> io::Result<PreparedRecall> {
        let started = Instant::now();
        match source {
            RecallSource::Episodic { query, scan_limit, top, max_scan_bytes, max_line_bytes } => {
                let limits = EpisodeSearchLimits { scan_limit: *scan_limit, top: *top,
                    max_line_bytes: *max_line_bytes, max_scan_bytes: Some(*max_scan_bytes) };
                let found = catalog.search_episodes_bounded(Arc::clone(&cas), query.as_deref().unwrap_or(self.question), limits)
                    .await.map_err(io::Error::other)?;
                let retrieval_seconds = started.elapsed().as_secs_f64();
                episodic::assemble(self, catalog, cas, found, *max_line_bytes, retrieval_seconds).await
            }
            RecallSource::Semantic { concept, scan_limit } => {
                let found = catalog.related_semantic(concept_message(SEMANTIC_COMPONENT, concept)?, *scan_limit).await.map_err(io::Error::other)?;
                let entries = found.claims.iter().cloned().map(IncludedMemory::Semantic).collect();
                let retrieval_seconds = started.elapsed().as_secs_f64();
                reviewed::assemble(self, catalog, cas, RetrievalTrace::Semantic(found), entries, retrieval_seconds).await
            }
            RecallSource::Associative { concept, depth_limit, scan_limit } => {
                let found = catalog.associate_semantic(concept_message(SEMANTIC_COMPONENT, concept)?, *depth_limit, *scan_limit)
                    .await.map_err(io::Error::other)?;
                let entries = found.associations.iter().map(|entry| IncludedMemory::Semantic(entry.claim.clone())).collect();
                let retrieval_seconds = started.elapsed().as_secs_f64();
                reviewed::assemble(self, catalog, cas, RetrievalTrace::Associative(found), entries, retrieval_seconds).await
            }
            RecallSource::Procedural { task, scan_limit } => {
                let found = catalog.lookup_procedures(concept_message(PROCEDURAL_COMPONENT, task)?, *scan_limit).await.map_err(io::Error::other)?;
                let entries = found.procedures.iter().cloned().map(IncludedMemory::Procedure).collect();
                let retrieval_seconds = started.elapsed().as_secs_f64();
                reviewed::assemble(self, catalog, cas, RetrievalTrace::Procedural(found), entries, retrieval_seconds).await
            }
        }
    }
}
