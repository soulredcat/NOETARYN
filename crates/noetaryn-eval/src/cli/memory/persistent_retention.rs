// SPDX-License-Identifier: Apache-2.0
//! Signed frozen episodic retention across independently provisioned snapshots.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_persistent_retention, PersistentRetentionBinding, PersistentRetentionExam, RetentionCatalog, RetentionCatalogs};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::catalog::{snapshot_inputs, connect_read_only, open_cas};
use super::{private_input, stage_binding, MAX_EXAM_BYTES, MAX_FROZEN_BINDING_BYTES};

struct DeclaredPersistentRetention {
    dir: PathBuf,
    binding: PersistentRetentionBinding,
    digest: Digest,
}

fn validate_binding(binding: &PersistentRetentionBinding, name: &str) -> io::Result<()> {
    binding.validate()?;
    if binding.catalog.protocol.name != name || binding.catalog.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("persistent retention binding requires the registered evaluator binary and protocol name"));
    }
    Ok(())
}

impl DeclaredPersistentRetention {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "persistent-retention-binding.json", MAX_FROZEN_BINDING_BYTES)?;
        let binding: PersistentRetentionBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored persistent retention binding"))?;
        validate_binding(&binding, name)?;
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_persistent_retention(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "persistent-retention-protocols", "persistent-retention-binding.json", MAX_FROZEN_BINDING_BYTES, |bytes| {
        let binding: PersistentRetentionBinding = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner persistent retention binding"))?;
        validate_binding(&binding, name)
    })?;
    let d = DeclaredPersistentRetention::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-persistent-retention") {
        return print_json(&env);
    }
    let b = &d.binding;
    print_json(&log::record(state, &log_path, "declare-persistent-retention", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": {"format": b.format, "format_version": b.format_version, "catalog": b.catalog, "candidate": b.candidate,
            "max_total_scanned_bytes": b.max_total_scanned_bytes, "max_evidence_bytes": b.max_evidence_bytes,
            "max_history_bytes": b.max_history_bytes, "max_total_replay_bytes": b.max_total_replay_bytes,
            "minimum_observation_gap_ms": b.minimum_observation_gap_ms, "minimum_added_records": b.minimum_added_records,
            "minimum_baseline_accuracy": b.minimum_baseline_accuracy, "minimum_baseline_gain_over_offline": b.minimum_baseline_gain_over_offline,
            "minimum_neutral_accuracy": b.minimum_neutral_accuracy, "minimum_interference_accuracy": b.minimum_interference_accuracy,
            "minimum_absent_accuracy": b.minimum_absent_accuracy, "minimum_neutral_retention": b.minimum_neutral_retention,
            "minimum_interference_retention": b.minimum_interference_retention, "maximum_interference_drop": b.maximum_interference_drop,
            "minimum_distractor_hit_gain": b.minimum_distractor_hit_gain}}))?)
}

pub(in crate::cli) fn score_persistent_retention(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredPersistentRetention::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-persistent-retention")
        .ok_or_else(|| invalid("declare the persistent retention protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("persistent retention declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-persistent-retention") {
        return print_json(env);
    }
    let started = Instant::now();
    let p = &d.binding.candidate;
    let bpe = d.binding.validate()?;
    let exam_path = d.dir.join("persistent-retention-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "persistent-retention-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("persistent-retention-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: PersistentRetentionExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private persistent retention exam"))?;
    exam.validate(&d.binding).map_err(|_| invalid("private persistent retention exam failed validation"))?;
    let (baseline_spec, baseline_cas) = snapshot_inputs(state, name, "baseline")?;
    let (neutral_spec, neutral_cas) = snapshot_inputs(state, name, "neutral")?;
    let (interference_spec, interference_cas) = snapshot_inputs(state, name, "interference")?;
    let checkpoint = read_stdin(p.checkpoint_bytes)?;
    let loaded = p.load_checkpoint(&checkpoint, &bpe)?;
    drop(checkpoint);
    let cfg = &loaded.config;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-persistent-retention") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed persistent retention exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-persistent-retention", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "baseline_records": exam.baseline.len(), "neutral_records": exam.neutral.len(),
                "interference_records": exam.interference.len(), "queries": exam.queries.len()}}))?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        let baseline = connect_read_only(&baseline_spec).await?;
        let neutral = connect_read_only(&neutral_spec).await?;
        let interference = connect_read_only(&interference_spec).await?;
        let catalogs = RetentionCatalogs {
            baseline: RetentionCatalog { catalog: &baseline, cas: open_cas(&baseline_cas)? },
            neutral: RetentionCatalog { catalog: &neutral, cas: open_cas(&neutral_cas)? },
            interference: RetentionCatalog { catalog: &interference, cas: open_cas(&interference_cas)? },
        };
        match p.scoring {
            Scoring::Cpu => evaluate_persistent_retention(&mut ModelScorer { layout: &loaded.layout, params: &loaded.params },
                &catalogs, &d.binding, &exam, threads()).await,
            Scoring::Cuda => {
                let mut device = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
                evaluate_persistent_retention(&mut device, &catalogs, &d.binding, &exam, threads()).await
            }
        }
    }).map_err(|_| invalid("private persistent retention evaluation failed"))?;
    print_json(&log::record(state, &log_path, "score-persistent-retention", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "candidate": {"sha256": p.checkpoint_sha256, "bytes": p.checkpoint_bytes,
            "parameters": loaded.layout.total, "model": cfg.model, "checkpoint_step": loaded.step,
            "tokenizer": p.tokenizer, "train_config_sha256": Digest::of(&serde_json::to_vec(cfg).map_err(io::Error::other)?)},
            "scoring": p.scoring, "metrics": result, "seconds": started.elapsed().as_secs_f64()}))?)
}
