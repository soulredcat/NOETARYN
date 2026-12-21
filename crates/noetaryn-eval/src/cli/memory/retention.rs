// SPDX-License-Identifier: Apache-2.0
//! Frozen working-context retention protocol and signed scoring.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_retention, RetentionBinding, RetentionExam};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::{private_input, stage_binding, MAX_EXAM_BYTES};

const MAX_RETENTION_BINDING_BYTES: u64 = 8 << 20;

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

pub(in crate::cli) fn declare_retention(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "retention-protocols", "retention-binding.json", MAX_RETENTION_BINDING_BYTES, |bytes| {
        let binding: RetentionBinding = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner retention binding"))?;
        binding.validate()?;
        if binding.protocol.name != name || binding.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
            return Err(invalid("examiner retention binding must name this protocol and evaluator binary"));
        }
        Ok(())
    })?;
    let d = DeclaredRetention::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-retention") {
        return print_json(&env);
    }
    print_json(&log::record(state, &log_path, "declare-retention", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": d.binding.protocol}))?)
}

pub(in crate::cli) fn score_retention(state: &State, name: &str) -> io::Result<()> {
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
