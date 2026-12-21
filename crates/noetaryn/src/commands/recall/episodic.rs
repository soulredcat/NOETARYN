// SPDX-License-Identifier: Apache-2.0
//! Bounded approved transcript replay into the local language context.

use std::io::{self, BufReader, Read};
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, EpisodeSearch};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_store::ObjectStore;

use super::prepare::{invalid, ContextReport, IncludedMemory, PreparedRecall, RecallContext, RetrievalTrace};

pub(super) async fn assemble(context: &RecallContext<'_>, catalog: &Catalog, cas: Arc<dyn ObjectStore>,
    found: EpisodeSearch, max_line_bytes: usize, retrieval_seconds: f64) -> io::Result<PreparedRecall> {
    let started = Instant::now();
    let bpe = context.bpe;
    let offline = WorkingContext::bounded_fresh_query(bpe, context.capacity, context.max_new, context.question)?
        .ok_or_else(|| invalid("memory question exceeds its reserved context budget"))?;
    let mut room = context.capacity - offline.len() - context.max_new - 1;
    let mut history_context = WorkingContext::new(bpe.digest(), bpe.vocab_size(), context.capacity)?;
    let mut report = ContextReport::default();
    let mut memory = Vec::new();
    for hit in &found.hits {
        if room == 0 { report.token_limit_reached = true; break; }
        let scanned = found.attempts.iter().find(|attempt| attempt.manifest == hit.episode && attempt.scanned)
            .ok_or_else(|| invalid("ranked episode is outside the verified scan"))?;
        if scanned.bytes > context.max_memory_bytes - report.considered_bytes {
            report.byte_limit_reached = true;
            break;
        }
        let entry = catalog.episode_info(&hit.episode).await.map_err(io::Error::other)?;
        if !entry.active || entry.record != scanned.record || entry.record_bytes != scanned.bytes {
            return Err(invalid("ranked episode changed or lost access"));
        }
        report.considered_bytes += entry.record_bytes;
        report.considered_records += 1;
        let reader = catalog.open_episode(Arc::clone(&cas), &entry.manifest).await.map_err(io::Error::other)?;
        let (history, summary) = WorkingContext::replay_bounded(bpe, (room + 1).max(5), entry.record,
            BufReader::new(reader.take(entry.record_bytes + 1)), max_line_bytes)?;
        if summary.record_bytes != entry.record_bytes || catalog.episode_info(&entry.manifest).await.map_err(io::Error::other)? != entry {
            return Err(invalid("approved episode changed during verified replay"));
        }
        let Some(history) = history else { report.token_limit_reached = true; break; };
        let tokens = history.pending().len() - 1;
        if tokens > room { report.token_limit_reached = true; break; }
        history_context.append_history(&history)?;
        room -= tokens;
        report.included_bytes += entry.record_bytes;
        memory.push(IncludedMemory::Episode(entry));
    }
    let prompt = history_context.frame_final_query(bpe, context.question, context.max_new)?;
    report.preparation_seconds = started.elapsed().as_secs_f64();
    Ok(PreparedRecall { prompt, memory, trace: RetrievalTrace::Episodic(found), context: report, retrieval_seconds })
}
