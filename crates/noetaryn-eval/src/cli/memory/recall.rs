// SPDX-License-Identifier: Apache-2.0
//! Signed frozen-candidate recall through the examiner's catalog.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_catalog_recall, CatalogRecallBinding, CatalogRecallExam};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::catalog::{catalog_inputs, connect_read_only, open_cas};
use super::{private_input, stage_binding, MAX_EXAM_BYTES, MAX_FROZEN_BINDING_BYTES};

struct DeclaredCatalogRecall {
    dir: PathBuf,
    binding: CatalogRecallBinding,
    digest: Digest,
}

fn validate_binding(binding: &CatalogRecallBinding, name: &str) -> io::Result<()> {
    binding.validate()?;
    let p = &binding.catalog.protocol;
    if p.name != name || p.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("catalog recall binding requires the registered evaluator binary and protocol name"));
    }
    Ok(())
}

impl DeclaredCatalogRecall {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "catalog-recall-binding.json", MAX_FROZEN_BINDING_BYTES)?;
        let binding: CatalogRecallBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored catalog recall binding"))?;
        validate_binding(&binding, name)?;
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_catalog_recall(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "catalog-recall-protocols", "catalog-recall-binding.json", MAX_FROZEN_BINDING_BYTES, |bytes| {
        let binding: CatalogRecallBinding = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner catalog recall binding"))?;
        validate_binding(&binding, name)
    })?;
    let d = DeclaredCatalogRecall::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-catalog-recall") {
        return print_json(&env);
    }
    let b = &d.binding;
    print_json(&log::record(state, &log_path, "declare-catalog-recall", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": {"catalog": b.catalog, "candidate": b.candidate,
            "max_history_bytes": b.max_history_bytes, "max_total_replay_bytes": b.max_total_replay_bytes,
            "minimum_direct_accuracy": b.minimum_direct_accuracy, "minimum_paraphrase_accuracy": b.minimum_paraphrase_accuracy,
            "minimum_absent_accuracy": b.minimum_absent_accuracy, "minimum_positive_gain": b.minimum_positive_gain}}))?)
}

pub(in crate::cli) fn score_catalog_recall(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredCatalogRecall::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-catalog-recall")
        .ok_or_else(|| invalid("declare the catalog recall protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("catalog recall declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-catalog-recall") {
        return print_json(env);
    }
    let started = Instant::now();
    let p = &d.binding.candidate;
    let bpe = d.binding.validate()?;
    let exam_path = d.dir.join("catalog-recall-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "catalog-recall-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("catalog-recall-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: CatalogRecallExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private catalog recall exam"))?;
    exam.validate(&d.binding).map_err(|_| invalid("private catalog recall exam failed validation"))?;
    let (spec, cas_path) = catalog_inputs(state, name)?;
    let checkpoint = read_stdin(p.checkpoint_bytes)?;
    let loaded = p.load_checkpoint(&checkpoint, &bpe)?;
    drop(checkpoint);
    let cfg = &loaded.config;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-catalog-recall") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed catalog recall exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-catalog-recall", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "records": exam.retrieval.records.len(), "queries": exam.retrieval.queries.len()}}))?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        let catalog = connect_read_only(&spec).await?;
        let cas = open_cas(&cas_path)?;
        match p.scoring {
            Scoring::Cpu => evaluate_catalog_recall(&mut ModelScorer { layout: &loaded.layout, params: &loaded.params },
                &catalog, cas, &d.binding, &exam, threads()).await,
            Scoring::Cuda => {
                let mut device = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
                evaluate_catalog_recall(&mut device, &catalog, cas, &d.binding, &exam, threads()).await
            }
        }
    }).map_err(|_| invalid("private catalog recall evaluation failed"))?;
    print_json(&log::record(state, &log_path, "score-catalog-recall", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "candidate": {"sha256": p.checkpoint_sha256, "bytes": p.checkpoint_bytes,
            "parameters": loaded.layout.total, "model": cfg.model, "checkpoint_step": loaded.step,
            "tokenizer": p.tokenizer, "train_config_sha256": Digest::of(&serde_json::to_vec(cfg).map_err(io::Error::other)?)},
            "scoring": p.scoring, "metrics": result, "seconds": started.elapsed().as_secs_f64()}))?)
}
