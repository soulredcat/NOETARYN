// SPDX-License-Identifier: Apache-2.0
//! Privately provisioned episodic ranking control.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_memory, MemoryExam, MemoryProtocol};
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::{private_input, stage_binding, MAX_EXAM_BYTES};

struct DeclaredMemory {
    dir: PathBuf,
    protocol: MemoryProtocol,
    digest: Digest,
}

impl DeclaredMemory {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "memory-protocol.json", MAX_PROTOCOL_BYTES)?;
        let protocol: MemoryProtocol = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored memory protocol"))?;
        protocol.validate()?;
        if protocol.name != name || protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("memory protocol requires its originally registered evaluator binary"));
        }
        Ok(Self { dir, protocol, digest: Digest::of(&bytes) })
    }

    fn log_path(&self) -> PathBuf {
        self.dir.join("log.jsonl")
    }
}

pub(in crate::cli) fn declare(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "memory-protocols", "memory-protocol.json", MAX_PROTOCOL_BYTES, |bytes| {
        let protocol: MemoryProtocol = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner memory protocol"))?;
        protocol.validate()?;
        if protocol.name != name || protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("examiner memory protocol must name this protocol and evaluator binary"));
        }
        Ok(())
    })?;
    let d = DeclaredMemory::open(state, name)?;
    if let Some((env, _)) = log::entries(&d.log_path())?.into_iter().find(|(_, s)| s["kind"] == "declare-memory") {
        return print_json(&env);
    }
    let subject = json!({"name": name, "sha256": d.digest});
    print_json(&log::record(state, &d.log_path(), "declare-memory", ("protocol", subject),
        json!({"rules": d.protocol}))?)
}

pub(in crate::cli) fn score(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredMemory::open(state, name)?;
    let entries = log::entries(&d.log_path())?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-memory")
        .ok_or_else(|| invalid("declare the memory protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("memory declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-memory") {
        return print_json(env);
    }
    let started = Instant::now();
    let exam_path = d.dir.join("memory-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "memory-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("memory-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: MemoryExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private memory exam"))?;
    exam.validate(&d.protocol)?;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-memory") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed memory exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &d.log_path(), "seal-memory", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "records": exam.records.len(), "queries": exam.queries.len()}}))?;
    }
    let result = evaluate_memory(&d.protocol, &exam).map_err(|_| invalid("private memory evaluation failed"))?;
    print_json(&log::record(state, &d.log_path(), "score-memory", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "metrics": result,
            "scope": "episodic ranking over examiner-provisioned records", "seconds": started.elapsed().as_secs_f64()}))?)
}
