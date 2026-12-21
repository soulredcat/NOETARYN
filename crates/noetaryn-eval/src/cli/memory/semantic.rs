// SPDX-License-Identifier: Apache-2.0
//! Signed independent semantic and associative retrieval evaluation.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_semantic_memory, SemanticMemoryExam, SemanticMemoryProtocol};
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::catalog::{catalog_inputs, connect_read_only, open_cas};
use super::{private_input, stage_binding, MAX_EXAM_BYTES};

struct DeclaredSemanticMemory {
    dir: PathBuf,
    protocol: SemanticMemoryProtocol,
    digest: Digest,
}

fn validate_protocol(protocol: &SemanticMemoryProtocol, name: &str) -> io::Result<()> {
    protocol.validate()?;
    if protocol.name != name || protocol.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("semantic memory protocol requires its registered evaluator binary and name"));
    }
    Ok(())
}

impl DeclaredSemanticMemory {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "semantic-memory-protocol.json", MAX_PROTOCOL_BYTES)?;
        let protocol: SemanticMemoryProtocol = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored semantic memory protocol"))?;
        validate_protocol(&protocol, name)?;
        Ok(Self { dir, protocol, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_semantic_memory(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "semantic-memory-protocols", "semantic-memory-protocol.json", MAX_PROTOCOL_BYTES, |bytes| {
        let protocol: SemanticMemoryProtocol = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner semantic memory protocol"))?;
        validate_protocol(&protocol, name)
    })?;
    let d = DeclaredSemanticMemory::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-semantic-memory") {
        return print_json(&env);
    }
    print_json(&log::record(state, &log_path, "declare-semantic-memory", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": d.protocol}))?)
}

pub(in crate::cli) fn score_semantic_memory(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredSemanticMemory::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-semantic-memory")
        .ok_or_else(|| invalid("declare the semantic memory protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("semantic memory declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-semantic-memory") {
        return print_json(env);
    }
    let started = Instant::now();
    let exam_path = d.dir.join("semantic-memory-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "semantic-memory-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("semantic-memory-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: SemanticMemoryExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private semantic memory exam"))?;
    exam.validate(&d.protocol)?;
    let (spec, cas_path) = catalog_inputs(state, name)?;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-semantic-memory") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed semantic memory exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-semantic-memory", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "claims": exam.claims.len(), "queries": exam.queries.len()}}))?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        let mut catalog = connect_read_only(&spec).await?;
        let cas = open_cas(&cas_path)?;
        evaluate_semantic_memory(&mut catalog, cas, &d.protocol, &exam).await
    })?;
    print_json(&log::record(state, &log_path, "score-semantic-memory", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "metrics": result,
            "scope": "reviewed semantic adjacency and associative traversal with verified claim identities",
            "seconds": started.elapsed().as_secs_f64()}))?)
}
