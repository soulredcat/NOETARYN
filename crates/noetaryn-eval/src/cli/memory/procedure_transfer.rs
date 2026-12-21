// SPDX-License-Identifier: Apache-2.0
//! Signed frozen procedural transfer through the examiner's catalog.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_procedure_transfer, ProcedureTransferBinding, ProcedureTransferExam};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_store::Digest;
use serde_json::json;

use crate::cli::{common::*, log};
use super::catalog::{catalog_inputs, connect_read_only, open_cas};
use super::{private_input, stage_binding, MAX_EXAM_BYTES, MAX_FROZEN_BINDING_BYTES};

struct DeclaredProcedureTransfer {
    dir: PathBuf,
    binding: ProcedureTransferBinding,
    digest: Digest,
}

fn validate_binding(binding: &ProcedureTransferBinding, name: &str) -> io::Result<()> {
    binding.validate()?;
    if binding.name != name || binding.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("procedure transfer binding requires the registered evaluator binary and protocol name"));
    }
    Ok(())
}

impl DeclaredProcedureTransfer {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "procedure-transfer-binding.json", MAX_FROZEN_BINDING_BYTES)?;
        let binding: ProcedureTransferBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored procedure transfer binding"))?;
        validate_binding(&binding, name)?;
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_procedure_transfer(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "procedure-transfer-protocols", "procedure-transfer-binding.json", MAX_FROZEN_BINDING_BYTES, |bytes| {
        let binding: ProcedureTransferBinding = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner procedure transfer binding"))?;
        validate_binding(&binding, name)
    })?;
    let d = DeclaredProcedureTransfer::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-procedure-transfer") {
        return print_json(&env);
    }
    let b = &d.binding;
    print_json(&log::record(state, &log_path, "declare-procedure-transfer", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": {"format": b.format, "format_version": b.format_version, "name": b.name, "evaluator_sha256": b.evaluator_sha256, "candidate": b.candidate,
            "scan_limit": b.scan_limit, "max_total_scanned": b.max_total_scanned, "max_verified_bytes": b.max_verified_bytes,
            "max_context_bytes": b.max_context_bytes, "max_total_context_bytes": b.max_total_context_bytes,
            "minimum_queries_per_class": b.minimum_queries_per_class, "minimum_application_recall": b.minimum_application_recall,
            "minimum_transfer_recall": b.minimum_transfer_recall, "maximum_absent_hit_rate": b.maximum_absent_hit_rate,
            "minimum_application_context_hit": b.minimum_application_context_hit, "minimum_transfer_context_hit": b.minimum_transfer_context_hit,
            "minimum_application_accuracy": b.minimum_application_accuracy, "minimum_transfer_accuracy": b.minimum_transfer_accuracy,
            "minimum_absent_accuracy": b.minimum_absent_accuracy, "minimum_transfer_gain_over_control": b.minimum_transfer_gain_over_control,
            "minimum_transfer_gain_over_offline": b.minimum_transfer_gain_over_offline}}))?)
}

pub(in crate::cli) fn score_procedure_transfer(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredProcedureTransfer::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-procedure-transfer")
        .ok_or_else(|| invalid("declare the procedure transfer protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("procedure transfer declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-procedure-transfer") {
        return print_json(env);
    }
    let started = Instant::now();
    let p = &d.binding.candidate;
    let bpe = d.binding.validate()?;
    let exam_path = d.dir.join("procedure-transfer-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "procedure-transfer-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("procedure-transfer-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: ProcedureTransferExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private procedure transfer exam"))?;
    exam.validate(&d.binding).map_err(|_| invalid("private procedure transfer exam failed validation"))?;
    let (spec, cas_path) = catalog_inputs(state, name)?;
    let checkpoint = read_stdin(p.checkpoint_bytes)?;
    let loaded = p.load_checkpoint(&checkpoint, &bpe)?;
    drop(checkpoint);
    let cfg = &loaded.config;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-procedure-transfer") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed procedure transfer exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-procedure-transfer", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "procedures": exam.procedures.len(), "tasks": exam.tasks.len()}}))?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        let mut catalog = connect_read_only(&spec).await?;
        let cas = open_cas(&cas_path)?;
        match p.scoring {
            Scoring::Cpu => evaluate_procedure_transfer(&mut ModelScorer { layout: &loaded.layout, params: &loaded.params },
                &mut catalog, cas, &d.binding, &exam, threads()).await,
            Scoring::Cuda => {
                let mut device = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
                evaluate_procedure_transfer(&mut device, &mut catalog, cas, &d.binding, &exam, threads()).await
            }
        }
    }).map_err(|_| invalid("private procedure transfer evaluation failed"))?;
    print_json(&log::record(state, &log_path, "score-procedure-transfer", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "candidate": {"sha256": p.checkpoint_sha256, "bytes": p.checkpoint_bytes,
            "parameters": loaded.layout.total, "model": cfg.model, "checkpoint_step": loaded.step,
            "tokenizer": p.tokenizer, "train_config_sha256": Digest::of(&serde_json::to_vec(cfg).map_err(io::Error::other)?)},
            "scoring": p.scoring, "metrics": result, "seconds": started.elapsed().as_secs_f64()}))?)
}
