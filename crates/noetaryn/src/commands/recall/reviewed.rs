// SPDX-License-Identifier: Apache-2.0
//! Complete reviewed claims and procedures through the shared context builder.

use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::Catalog;
use noetaryn_cognition::reviewed_context::{ContextBudget, ReviewedContext};
use noetaryn_store::ObjectStore;

use super::prepare::{invalid, ContextReport, IncludedMemory, PreparedRecall, RecallContext, RetrievalTrace};

pub(super) async fn assemble(context: &RecallContext<'_>, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>,
    trace: RetrievalTrace, entries: Vec<IncludedMemory>, retrieval_seconds: f64) -> io::Result<PreparedRecall> {
    let started = Instant::now();
    let mut budget = ContextBudget::new(context.bpe, context.capacity, context.max_new, context.max_memory_bytes, context.max_memory_bytes)?;
    let offline = budget.offline(context.question)?;
    let heading = match trace {
        RetrievalTrace::Semantic(_) | RetrievalTrace::Associative(_) => "Reviewed observations (human assessments):\n",
        RetrievalTrace::Procedural(_) => "Reviewed procedures (human assessments):\n",
        RetrievalTrace::Episodic(_) => return Err(invalid("reviewed-record context requires semantic or procedural memory")),
    };
    let mut assembled = ReviewedContext::new(heading, &offline);
    let mut memory = Vec::new();
    for entry in entries {
        let (manifest, digest, status, label) = match &entry {
            IncludedMemory::Semantic(info) => (info.manifest, info.record, info.review_status, "Claim"),
            IncludedMemory::Procedure(info) => (info.manifest, info.record, info.review_status, "Procedure"),
            IncludedMemory::Episode(_) => return Err(invalid("reviewed-record context cannot contain episodic memory")),
        };
        let size = cas.size(&digest).map_err(io::Error::other)?.filter(|&size| size > 0)
            .ok_or_else(|| invalid("reviewed record is missing or empty"))?;
        if !budget.can_consider(&mut assembled, size)? {
            break;
        }
        entry.recheck(catalog).await?;
        let bytes = match &entry {
            IncludedMemory::Semantic(_) => catalog.read_semantic(Arc::clone(&cas), &manifest).await,
            IncludedMemory::Procedure(_) => catalog.read_procedure(Arc::clone(&cas), &manifest).await,
            IncludedMemory::Episode(_) => return Err(invalid("reviewed-record context cannot contain episodic memory")),
        }.map_err(io::Error::other)?;
        entry.recheck(catalog).await?;
        if bytes.len() as u64 != size {
            return Err(invalid("reviewed record changed size during verification"));
        }
        if !budget.append(&mut assembled, label, manifest, status, &bytes, context.question)? { break; }
        memory.push(entry);
    }
    let used = assembled.finish(started.elapsed().as_secs_f64());
    let report = ContextReport { considered_records: used.considered_records, considered_bytes: used.considered_bytes,
        included_bytes: used.included_bytes, byte_limit_reached: used.byte_limit_reached, token_limit_reached: used.token_limit_reached,
        preparation_seconds: used.seconds };
    Ok(PreparedRecall { prompt: used.prompt, memory, trace, context: report, retrieval_seconds })
}
