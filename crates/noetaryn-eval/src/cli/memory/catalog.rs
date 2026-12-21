// SPDX-License-Identifier: Apache-2.0
//! Signed catalog retrieval protocol over an examiner-owned catalog and CAS.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_eval::custody::{check_private_dir, invalid, write_new, State};
use noetaryn_eval::memory::{evaluate_catalog_memory, CatalogMemoryBinding, CatalogMemoryExam};
use noetaryn_store::{CasOptions, Digest, LocalCas};
use serde_json::json;

use crate::cli::{common::*, log};
use super::{private_input, stage_binding, MAX_EXAM_BYTES};

struct DeclaredCatalogMemory {
    dir: PathBuf,
    binding: CatalogMemoryBinding,
    digest: Digest,
}

fn validate_binding(binding: &CatalogMemoryBinding, name: &str) -> io::Result<()> {
    binding.validate()?;
    if binding.protocol.name != name || binding.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("catalog memory binding requires the registered evaluator binary and protocol name"));
    }
    Ok(())
}

impl DeclaredCatalogMemory {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, "catalog-memory-binding.json", MAX_PROTOCOL_BYTES)?;
        let binding: CatalogMemoryBinding = serde_json::from_slice(&bytes)
            .map_err(|_| invalid("invalid stored catalog memory binding"))?;
        validate_binding(&binding, name)?;
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_catalog_memory(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    stage_binding(state, name, "catalog-memory-protocols", "catalog-memory-binding.json", MAX_PROTOCOL_BYTES, |bytes| {
        let binding: CatalogMemoryBinding = serde_json::from_slice(bytes)
            .map_err(|_| invalid("invalid examiner catalog memory binding"))?;
        validate_binding(&binding, name)
    })?;
    let d = DeclaredCatalogMemory::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-catalog-memory") {
        return print_json(&env);
    }
    print_json(&log::record(state, &log_path, "declare-catalog-memory", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": d.binding}))?)
}

/// The examiner controls the local connection independently of the candidate.
/// Neither the connection settings nor paths are part of the public receipt.
fn catalog_directory(state: &State, name: &str) -> io::Result<PathBuf> {
    let root = state.root().join("catalog-memory-catalogs");
    check_private_dir(&root)?;
    let dir = root.join(name);
    check_private_dir(&dir)?;
    Ok(dir)
}

fn catalog_inputs_at(dir: &Path) -> io::Result<(ConnectionSpec, PathBuf)> {
    let bytes = private_input(dir, "connection", 16 << 10)?;
    let conninfo = std::str::from_utf8(&bytes).map_err(|_| invalid("invalid private catalog connection input"))?;
    let spec = ConnectionSpec::parse(conninfo.trim()).map_err(|_| invalid("invalid private catalog connection input"))?;
    let cas = dir.join("cas");
    check_private_dir(&cas)?;
    Ok((spec, cas))
}

pub(super) fn catalog_inputs(state: &State, name: &str) -> io::Result<(ConnectionSpec, PathBuf)> {
    catalog_inputs_at(&catalog_directory(state, name)?)
}

pub(super) fn snapshot_inputs(state: &State, name: &str, snapshot: &str) -> io::Result<(ConnectionSpec, PathBuf)> {
    catalog_inputs_at(&catalog_directory(state, name)?.join(snapshot))
}

pub(super) async fn connect_read_only(spec: &ConnectionSpec) -> io::Result<Catalog> {
    Catalog::open_read_only(spec).await.map_err(|_| invalid("private read-only catalog connection failed"))
}

pub(super) fn open_cas(path: &Path) -> io::Result<Arc<LocalCas>> {
    LocalCas::open(path, CasOptions::default()).map(Arc::new).map_err(|_| invalid("private catalog object store open failed"))
}

pub(in crate::cli) fn score_catalog_memory(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredCatalogMemory::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-catalog-memory")
        .ok_or_else(|| invalid("declare the catalog memory protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("catalog memory declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-catalog-memory") {
        return print_json(env);
    }
    let started = Instant::now();
    let exam_path = d.dir.join("catalog-memory-exam.json");
    let bytes = if exam_path.exists() {
        private_input(&d.dir, "catalog-memory-exam.json", MAX_EXAM_BYTES)?
    } else {
        private_input(&state.root().join("catalog-memory-exams"), &format!("{name}.json"), MAX_EXAM_BYTES)?
    };
    let digest = Digest::of(&bytes);
    let exam: CatalogMemoryExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private catalog memory exam"))?;
    exam.validate(&d.binding)?;
    let (spec, cas_path) = catalog_inputs(state, name)?;
    let subject = json!({"name": name, "sha256": d.digest});
    if let Some((_, sealed)) = entries.iter().find(|(_, s)| s["kind"] == "seal-catalog-memory") {
        if sealed["exam"]["sha256"] != digest.to_hex() {
            return Err(invalid("sealed catalog memory exam digest mismatch"));
        }
    } else {
        if !exam_path.exists() {
            write_new(&exam_path, &bytes)?;
        }
        log::record(state, &log_path, "seal-catalog-memory", ("protocol", subject.clone()),
            json!({"exam": {"sha256": digest, "records": exam.records.len(), "queries": exam.queries.len()}}))?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        let catalog = connect_read_only(&spec).await?;
        let cas = open_cas(&cas_path)?;
        evaluate_catalog_memory(&catalog, cas, &d.binding, &exam).await
    })?;
    print_json(&log::record(state, &log_path, "score-catalog-memory", ("protocol", subject),
        json!({"exam": {"sha256": digest}, "catalog_records_sha256": result.catalog_records_sha256,
            "scan_records_sha256": result.scan_records_sha256, "metrics": result.metrics,
            "scope": "episodic ranking through native catalog and verified CAS", "seconds": started.elapsed().as_secs_f64()}))?)
}
