// SPDX-License-Identifier: Apache-2.0
//! On-disk layout of a generated G1 dataset. Generation writes two
//! directories so the exam never sits beside training inputs:
//!
//! * training directory: `train.ntks`, `control-train.ntks` (same English,
//!   permuted reasoning answers), `english-valid.txt`, `reasoning-train.jsonl`
//!   and `dataset.json` (config, audit, file digests; never the seeds);
//! * exam directory: `english-test.txt`, `agreement.jsonl`,
//!   `reasoning-test.jsonl`, `reasoning-ood.jsonl` and `exam.json`.
//!
//! The training process opens only the training directory.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use noetaryn_store::formats::tokenshard::{TokenShard, TokenShardWriter};
use noetaryn_store::Digest;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::corpus::synth::{AgreementPair, Corpus, Example, SplitAudit, SynthConfig, GENERATOR_VERSION};
use crate::corpus::tokenizer::{self, encode_document, VOCAB_SIZE};
use crate::training::write_atomic;

pub const DATASET_FORMAT: &str = "noetaryn.g1-dataset";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDigest {
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetRecord {
    pub format: String,
    pub format_version: u32,
    pub part: String,
    pub generator_version: String,
    pub tokenizer_sha256: String,
    pub language: String,
    pub rights: String,
    pub config: SynthConfig,
    pub audit: SplitAudit,
    pub files: BTreeMap<String, FileDigest>,
}

pub(crate) fn put(dir: &Path, name: &str, bytes: &[u8], files: &mut BTreeMap<String, FileDigest>) -> io::Result<()> {
    write_atomic(&dir.join(name), bytes)?;
    files.insert(name.to_owned(), FileDigest { sha256: Digest::of(bytes).to_hex(), bytes: bytes.len() as u64 });
    Ok(())
}

pub(crate) fn lines(docs: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for d in docs {
        debug_assert!(!d.contains('\n'));
        out.extend_from_slice(d.as_bytes());
        out.push(b'\n');
    }
    out
}

fn jsonl<T: Serialize>(items: &[T]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    for item in items {
        serde_json::to_writer(&mut out, item).map_err(io::Error::other)?;
        out.push(b'\n');
    }
    Ok(out)
}

/// A token shard of `docs`, each encoded with tokenizer v1.
pub(crate) fn shard_of<S: AsRef<str>>(docs: impl IntoIterator<Item = S>) -> io::Result<Vec<u8>> {
    let mut w = TokenShardWriter::new(Vec::new(), tokenizer::digest(), VOCAB_SIZE as u32).map_err(io::Error::other)?;
    for d in docs {
        w.push_document(&encode_document(d.as_ref())).map_err(io::Error::other)?;
    }
    w.finish().map_err(io::Error::other)
}

fn shard(english: &[String], reasoning: &[Example]) -> io::Result<Vec<u8>> {
    shard_of(english.iter().map(|d| Cow::Borrowed(d.as_str())).chain(reasoning.iter().map(|e| Cow::Owned(e.text()))))
}

fn record(part: &str, config: &SynthConfig, audit: &SplitAudit, files: BTreeMap<String, FileDigest>) -> DatasetRecord {
    DatasetRecord {
        format: DATASET_FORMAT.to_owned(),
        format_version: 1,
        part: part.to_owned(),
        generator_version: GENERATOR_VERSION.to_owned(),
        tokenizer_sha256: tokenizer::digest().to_hex(),
        language: "en".to_owned(),
        rights: "generated locally by noetaryn-synth from private seeds; no third-party content".to_owned(),
        config: *config,
        audit: audit.clone(),
        files,
    }
}

/// Writes both directories; returns their records.
pub fn write(corpus: &Corpus, config: &SynthConfig, control_seed: u64, train_dir: &Path, exam_dir: &Path) -> io::Result<(DatasetRecord, DatasetRecord)> {
    config.validate().map_err(bad)?;
    fs::create_dir_all(train_dir)?;
    fs::create_dir_all(exam_dir)?;
    let mut files = BTreeMap::new();
    put(train_dir, "train.ntks", &shard(&corpus.english_train, &corpus.reasoning_train)?, &mut files)?;
    let control = corpus.shuffled_answer_control(control_seed);
    put(train_dir, "control-train.ntks", &shard(&corpus.english_train, &control)?, &mut files)?;
    put(train_dir, "english-valid.txt", &lines(&corpus.english_valid), &mut files)?;
    put(train_dir, "reasoning-train.jsonl", &jsonl(&corpus.reasoning_train)?, &mut files)?;
    let train = record("train", config, &corpus.audit, files);
    write_atomic(&train_dir.join("dataset.json"), &serde_json::to_vec_pretty(&train).map_err(io::Error::other)?)?;

    let mut files = BTreeMap::new();
    put(exam_dir, "english-test.txt", &lines(&corpus.english_test), &mut files)?;
    put(exam_dir, "agreement.jsonl", &jsonl(&corpus.agreement)?, &mut files)?;
    put(exam_dir, "reasoning-test.jsonl", &jsonl(&corpus.reasoning_test)?, &mut files)?;
    put(exam_dir, "reasoning-ood.jsonl", &jsonl(&corpus.reasoning_ood)?, &mut files)?;
    let exam = record("exam", config, &corpus.audit, files);
    write_atomic(&exam_dir.join("exam.json"), &serde_json::to_vec_pretty(&exam).map_err(io::Error::other)?)?;
    Ok((train, exam))
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Reads a record and checks every listed file against its digest.
pub fn open(dir: &Path, record_name: &str) -> io::Result<DatasetRecord> {
    let rec: DatasetRecord = serde_json::from_slice(&fs::read(dir.join(record_name))?).map_err(|e| bad(e.to_string()))?;
    if rec.format != DATASET_FORMAT || rec.format_version != 1 {
        return Err(bad(format!("{record_name}: unsupported dataset format")));
    }
    rec.config.validate().map_err(bad)?;
    if rec.tokenizer_sha256 != tokenizer::digest().to_hex() {
        return Err(bad("dataset was tokenized with a different tokenizer"));
    }
    for (name, want) in &rec.files {
        let (digest, bytes) = Digest::of_reader(&mut fs::File::open(dir.join(name))?, 1 << 20)?;
        if digest.to_hex() != want.sha256 || bytes != want.bytes {
            return Err(bad(format!("{name}: content does not match {record_name}")));
        }
    }
    Ok(rec)
}

pub fn read_lines(path: &Path) -> io::Result<Vec<String>> {
    BufReader::new(fs::File::open(path)?).lines().collect()
}

pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> io::Result<Vec<T>> {
    let mut out = Vec::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        out.push(serde_json::from_str(&line?).map_err(|e| bad(format!("{}: {e}", path.display())))?);
    }
    Ok(out)
}

pub fn read_shard_documents(path: &Path) -> io::Result<Vec<Vec<u32>>> {
    let bytes = fs::read(path)?;
    let shard = TokenShard::parse(&bytes).map_err(|e| bad(e.to_string()))?;
    if shard.tokenizer != tokenizer::digest() {
        return Err(bad("token shard has a different tokenizer"));
    }
    Ok((0..shard.document_count).map(|d| shard.document(d)).collect())
}

#[derive(Debug, Clone)]
pub struct Exam {
    pub record: DatasetRecord,
    pub english_test: Vec<String>,
    pub agreement: Vec<AgreementPair>,
    pub reasoning_test: Vec<Example>,
    pub reasoning_ood: Vec<Example>,
}

impl Exam {
    pub fn load(dir: &Path) -> io::Result<Self> {
        let record = open(dir, "exam.json")?;
        Ok(Self {
            record,
            english_test: read_lines(&dir.join("english-test.txt"))?,
            agreement: read_jsonl(&dir.join("agreement.jsonl"))?,
            reasoning_test: read_jsonl(&dir.join("reasoning-test.jsonl"))?,
            reasoning_ood: read_jsonl(&dir.join("reasoning-ood.jsonl"))?,
        })
    }
}

/// Writes a JSON value followed by a newline to `out`.
pub fn emit<T: Serialize>(out: &mut impl Write, value: &T) -> io::Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::synth::SplitSeeds;

    #[test]
    fn write_open_and_detect_tampering() {
        let config = SynthConfig {
            english_train_bytes: 20_000,
            english_valid_documents: 10,
            english_test_documents: 10,
            reasoning_train_per_family: 100,
            reasoning_test_per_family: 20,
            reasoning_ood_per_family: 10,
            agreement_pairs_per_condition: 10,
            add_answer_lsd_first: false,
            chain_answer_trace: false,
            chain_answer_queries: false,
            chain_extra_queries: 0,
        };
        let corpus = Corpus::generate(&config, &SplitSeeds { train: 1, valid: 2, test: 3 });
        let dir = tempfile::tempdir().unwrap();
        let (train, exam) = (dir.path().join("train"), dir.path().join("exam"));
        write(&corpus, &config, 9, &train, &exam).unwrap();
        open(&train, "dataset.json").unwrap();
        let loaded = Exam::load(&exam).unwrap();
        assert_eq!(loaded.reasoning_test, corpus.reasoning_test);
        assert_eq!(loaded.english_test, corpus.english_test);
        let docs = read_shard_documents(&train.join("train.ntks")).unwrap();
        assert_eq!(docs.len(), corpus.english_train.len() + corpus.reasoning_train.len());
        assert_eq!(tokenizer::decode(&docs[0]), corpus.english_train[0]);
        fs::write(exam.join("english-test.txt"), "tampered\n").unwrap();
        assert!(Exam::load(&exam).is_err());
    }
}
