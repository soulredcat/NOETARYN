// SPDX-License-Identifier: Apache-2.0
//! B3 retrieval and working-context retention evaluation. Only the examiner provisions protocols and exam
//! contents. Repeated commands recover existing signed statements.

use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use noetaryn_eval::custody::{check_private_dir, ensure_dir, invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_memory, evaluate_retention, MemoryExam, MemoryProtocol, RetentionBinding, RetentionExam};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::Digest;
use serde_json::json;

use super::*;

const MAX_EXAM_BYTES: u64 = 64 << 20;
const MAX_RETENTION_BINDING_BYTES: u64 = 8 << 20;

fn private_input(dir: &Path, filename: &str, limit: u64) -> io::Result<Vec<u8>> {
    check_private_dir(dir)?;
    let path = dir.join(filename);
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.uid() != fs::metadata(dir)?.uid() || metadata.mode() & 0o077 != 0 {
        return Err(invalid("memory evaluation input must be an examiner-owned private regular file"));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid("private memory evaluation input exceeds its byte limit"));
    }
    Ok(bytes)
}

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

pub(super) fn declare(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let dir = state.protocol_dir(name)?;
    let path = dir.join("memory-protocol.json");
    if !path.exists() {
        let bytes = private_input(&state.root().join("memory-protocols"), &format!("{name}.json"), MAX_PROTOCOL_BYTES)?;
        let protocol: MemoryProtocol = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid examiner memory protocol"))?;
        protocol.validate()?;
        if protocol.name != name || protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("examiner memory protocol must name this protocol and evaluator binary"));
        }
        ensure_dir(&state.root().join("protocols"))?;
        ensure_dir(&dir)?;
        for entry in fs::read_dir(&dir)? {
            if entry?.file_name() != ".memory-protocol.json.tmp" {
                return Err(invalid("protocol name is already used"));
            }
        }
        write_new(&path, &bytes)?;
    }
    let d = DeclaredMemory::open(state, name)?;
    if let Some((env, _)) = log::entries(&d.log_path())?.into_iter().find(|(_, s)| s["kind"] == "declare-memory") {
        return print_json(&env);
    }
    let subject = json!({"name": name, "sha256": d.digest});
    print_json(&log::record(state, &d.log_path(), "declare-memory", ("protocol", subject),
        json!({"rules": d.protocol}))?)
}

pub(super) fn score(state: &State, name: &str) -> io::Result<()> {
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

struct DeclaredRetention {
    dir: PathBuf,
    binding: RetentionBinding,
    digest: Digest,
}

impl DeclaredRetention {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "retention-binding.json", MAX_RETENTION_BINDING_BYTES)?;
        let binding: RetentionBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored retention binding"))?;
        binding.validate()?;
        if binding.protocol.name != name || binding.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("retention protocol requires its registered evaluator binary"));
        }
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(super) fn declare_retention(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let dir = state.protocol_dir(name)?;
    let path = dir.join("retention-binding.json");
    if !path.exists() {
        let bytes = private_input(&state.root().join("retention-protocols"), &format!("{name}.json"), MAX_RETENTION_BINDING_BYTES)?;
        let binding: RetentionBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid examiner retention binding"))?;
        binding.validate()?;
        if binding.protocol.name != name || binding.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("examiner retention binding must name this protocol and evaluator binary"));
        }
        ensure_dir(&state.root().join("protocols"))?;
        ensure_dir(&dir)?;
        for entry in fs::read_dir(&dir)? {
            if entry?.file_name() != ".retention-binding.json.tmp" {
                return Err(invalid("protocol name is already used"));
            }
        }
        write_new(&path, &bytes)?;
    }
    let d = DeclaredRetention::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-retention") {
        return print_json(&env);
    }
    print_json(&log::record(state, &log_path, "declare-retention", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": d.binding.protocol}))?)
}

pub(super) fn score_retention(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredRetention::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-retention")
        .ok_or_else(|| invalid("declare the retention protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("retention declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-retention") {
        return print_json(env);
    }
    let started = Instant::now();
    let p = &d.binding.protocol;
    let bpe = d.binding.validate()?;
    let exam_path = d.dir.join("retention-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "retention-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("retention-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: RetentionExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private retention exam"))?;
    exam.validate(&d.binding).map_err(|_| invalid("private retention exam failed validation"))?;
    let checkpoint = read_stdin(p.checkpoint_bytes)?;
    if checkpoint.len() as u64 != p.checkpoint_bytes || Digest::of(&checkpoint) != p.checkpoint_sha256 {
        return Err(invalid("checkpoint differs from the registered frozen candidate"));
    }
    let loaded = load_frozen_checkpoint(&checkpoint)?;
    drop(checkpoint);
    let cfg = &loaded.config;
    if cfg.tokenizer != Some(p.tokenizer) || cfg.model.vocab != bpe.vocab_size() as usize
        || cfg.model.ctx < p.context_tokens || !cfg.model.steps.is_shared() {
        return Err(invalid("candidate tokenizer, role interface or context does not match retention protocol"));
    }
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-retention") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed retention exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-retention", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "tasks": exam.tasks.len()}}))?;
    }
    let result = match p.scoring {
        Scoring::Cpu => evaluate_retention(&mut ModelScorer { layout: &loaded.layout, params: &loaded.params }, &d.binding, &exam, threads()),
        Scoring::Cuda => {
            let mut device = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
            evaluate_retention(&mut device, &d.binding, &exam, threads())
        }
    }.map_err(|_| invalid("private retention evaluation failed"))?;
    print_json(&log::record(state, &log_path, "score-retention", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "candidate": {"sha256": p.checkpoint_sha256, "bytes": p.checkpoint_bytes,
            "parameters": loaded.layout.total, "model": cfg.model, "checkpoint_step": loaded.step,
            "tokenizer": p.tokenizer, "train_config_sha256": Digest::of(&serde_json::to_vec(cfg).map_err(io::Error::other)?)},
            "scoring": p.scoring, "metrics": result, "seconds": started.elapsed().as_secs_f64()}))?)
}
