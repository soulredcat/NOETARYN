// SPDX-License-Identifier: Apache-2.0
//! Protocol constants and defaults, report types and shared helpers.

use std::fs;
use std::io::{self};
use std::path::Path;
use std::time::Instant;

use noetaryn_learn::corpus::dataset::{self, Exam};
use noetaryn_learn::evaluation::scoring::{ExamSplits, Metrics};
use noetaryn_learn::model::{ModelConfig, Steps};
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::corpus::synth::SynthConfig;
use noetaryn_learn::training::{peak_rss_bytes, write_atomic};
use noetaryn_learn::build_features;
use noetaryn_learn::corpus::tokenizer;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROTOCOL: &str = "g1-prereg-1";

/// Pre-registered dataset sizes (docs/experiments/G1.md).
pub const DEFAULT_SYNTH: SynthConfig = SynthConfig {
    english_train_bytes: 6_000_000,
    english_valid_documents: 300,
    english_test_documents: 1_000,
    reasoning_train_per_family: 30_000,
    reasoning_test_per_family: 1_000,
    reasoning_ood_per_family: 500,
    agreement_pairs_per_condition: 1_000,
    add_answer_lsd_first: false,
    chain_answer_trace: false,
    chain_answer_queries: false,
    chain_extra_queries: 0,
};

/// Pre-registered model shape (docs/experiments/G1.md).
pub const DEFAULT_MODEL: ModelConfig = ModelConfig { vocab: tokenizer::VOCAB_SIZE, ctx: 128, d_model: 128, n_layer: 4, n_head: 4, d_ff: 512, steps: Steps::Shared };

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SeedFile {
    pub(super) train: u64,
    pub(super) valid: u64,
    pub(super) test: u64,
    pub(super) control: u64,
}

#[derive(Debug, Serialize)]
pub(super) struct EvaluationReport {
    pub(super) format: &'static str,
    pub(super) format_version: u32,
    pub(super) evaluation_protocol_version: &'static str,
    pub(super) evaluator: &'static str,
    pub(super) candidate: Value,
    pub(super) exam_record_sha256: String,
    pub(super) exam: dataset::DatasetRecord,
    pub(super) metrics: Metrics,
    pub(super) threads: usize,
    pub(super) seconds: f64,
    pub(super) peak_rss_bytes: Option<u64>,
    pub(super) build_features: Vec<&'static str>,
}

pub(super) fn threads_or_default(t: Option<usize>) -> usize {
    t.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

pub(super) fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> io::Result<T> {
    serde_json::from_slice(&fs::read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", path.display())))
}

pub(super) fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(path, &bytes)
}

pub(super) fn exam_report(exam_dir: &Path, candidate: Value, metrics: Metrics, threads: usize, started: Instant, exam: Exam) -> io::Result<EvaluationReport> {
    Ok(EvaluationReport {
        format: "noetaryn.g1-evaluation",
        format_version: 1,
        evaluation_protocol_version: PROTOCOL,
        evaluator: "candidate-side harness (not an independent evaluation)",
        candidate,
        exam_record_sha256: Digest::of(&fs::read(exam_dir.join("exam.json"))?).to_hex(),
        exam: exam.record,
        metrics,
        threads,
        seconds: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak_rss_bytes(),
        build_features: build_features(),
    })
}

pub(super) fn splits(exam: &Exam) -> ExamSplits<'_> {
    ExamSplits {
        english_test: &exam.english_test,
        agreement: &exam.agreement,
        reasoning_test: &exam.reasoning_test,
        reasoning_ood: &exam.reasoning_ood,
    }
}

pub(super) fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

pub(super) fn metrics_of(report: &Value) -> io::Result<Metrics> {
    serde_json::from_value(report["metrics"].clone()).map_err(invalid)
}

pub(super) fn cell(p: Option<&Proportion>) -> String {
    p.map_or_else(|| "–".to_owned(), |p| format!("{:.1} [{:.1}, {:.1}]", 100.0 * p.rate, 100.0 * p.ci95[0], 100.0 * p.ci95[1]))
}
