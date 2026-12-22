// SPDX-License-Identifier: Apache-2.0
//! Held-out pools in the state directory: `holdout` draws the hold-out from
//! an unsplit pool on standard input and keeps its text, `heldout-keys`
//! prints the identities the researcher may know, and `check-pool` checks a
//! training pool on standard input against it, and `admission-messages` and
//! `admission-exam` re-run A1 on a checked training pool. Each pool has its
//! own signed log.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::admission;
use noetaryn_eval::custody::{ensure_dir, invalid, write_new, State};
use noetaryn_eval::holdout::{check, draw, identities, Rates};
use noetaryn_store::Digest;
use noetaryn_text::Document;
use serde_json::{json, Value};

use super::*;

const STDIN_BUFFER: usize = 1 << 20;

/// A held-out pool's directory, named by the researcher.
struct HeldOut {
    dir: PathBuf,
    name: String,
}

impl HeldOut {
    fn at(state: &State, name: &str) -> io::Result<Self> {
        Ok(Self { dir: state.pool_dir(name)?, name: name.to_owned() })
    }

    fn open(state: &State, name: &str) -> io::Result<(Self, Digest, Vec<Document>)> {
        let p = Self::at(state, name)?;
        let summary: Value = serde_json::from_slice(&fs::read(p.dir.join("holdout.json")).map_err(|_| invalid(format!("pool {name} has no hold-out")))?)
            .map_err(|e| invalid(e.to_string()))?;
        let pool = serde_json::from_value(summary["pool_sha256"].clone()).map_err(|e| invalid(e.to_string()))?;
        let held = Document::parse_shard(&fs::read(p.dir.join("heldout.jsonl"))?).map_err(io::Error::other)?;
        for doc in &held {
            doc.verify().map_err(io::Error::other)?;
        }
        if summary["identities_sha256"].as_str() != Some(Digest::of(identities(&held).as_bytes()).to_hex().as_str()) {
            return Err(invalid("held-out identities differ from their recorded digest"));
        }
        Ok((p, pool, held))
    }

    fn record(&self, state: &State, pool: &Digest, kind: &str, body: Value) -> io::Result<()> {
        let subject = json!({"name": self.name, "sha256": pool});
        print_json(&log::record(state, &self.dir.join("log.jsonl"), kind, ("pool", subject), body)?)
    }
}

pub(super) fn holdout(state: &State, name: &str, pool: Digest, rates: Rates) -> io::Result<()> {
    let _lock = state.lock()?;
    let p = HeldOut::at(state, name)?;
    if p.dir.exists() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("pool {name} already has a hold-out")));
    }
    let seed = getrandom::u64().map_err(|e| io::Error::other(format!("operating-system randomness: {e}")))?;
    let started = Instant::now();
    let (held, summary) = draw(BufReader::with_capacity(STDIN_BUFFER, io::stdin()), seed, rates)?;
    if summary.pool_sha256 != pool {
        return Err(invalid(format!("standard input carries pool {}, not {pool}", summary.pool_sha256)));
    }
    ensure_dir(p.dir.parent().ok_or_else(|| invalid("pool path"))?)?;
    ensure_dir(&p.dir)?;
    write_new(&p.dir.join("seed.json"), &serde_json::to_vec(&json!({"seed": seed})).map_err(io::Error::other)?)?;
    let mut text = Vec::new();
    for d in &held {
        serde_json::to_writer(&mut text, d).map_err(io::Error::other)?;
        text.push(b'\n');
    }
    write_new(&p.dir.join("heldout.jsonl"), &text)?;
    write_new(&p.dir.join("holdout.json"), &serde_json::to_vec_pretty(&summary).map_err(io::Error::other)?)?;
    let body = json!({
        "holdout": summary,
        "seconds": started.elapsed().as_secs_f64(),
        "limitations": ["The seed and the held-out text stay in the evaluator's state; the researcher receives only the identities, whose SHA-256 is stated here."],
    });
    p.record(state, &pool, "holdout", body)
}

pub(super) fn heldout_keys(state: &State, name: &str) -> io::Result<()> {
    let (_, _, held) = HeldOut::open(state, name)?;
    io::stdout().lock().write_all(identities(&held).as_bytes())
}

pub(super) fn check_pool(state: &State, name: &str, train: Digest) -> io::Result<()> {
    let _lock = state.lock()?;
    let (p, pool, held) = HeldOut::open(state, name)?;
    let started = Instant::now();
    let summary = check(BufReader::with_capacity(STDIN_BUFFER, io::stdin()), &pool, &held, threads(), &p.dir)?;
    if summary.training_pool_sha256 != train {
        return Err(invalid(format!("standard input carries pool {}, not {train}", summary.training_pool_sha256)));
    }
    let body = json!({"training_pool": summary, "seconds": started.elapsed().as_secs_f64()});
    p.record(state, &pool, "training-pool", body)
}

pub(super) fn pool_log(state: &State, name: &str) -> io::Result<()> {
    log::print_log(&HeldOut::at(state, name)?.dir.join("log.jsonl"))
}

/// The documents and signed evidence that the declared training pool has
/// already been screened against this hold-out.
pub(super) struct CheckedPool {
    pub pool: Digest,
    pub held: Vec<Document>,
    pub training_receipt: Digest,
}

pub(super) fn checked_pool(state: &State, name: &str, train: Digest) -> io::Result<CheckedPool> {
    let (p, pool, held) = HeldOut::open(state, name)?;
    let hash = train.to_hex();
    let receipt = log::entries(&p.dir.join("log.jsonl"))?.into_iter().find(|(_, s)| {
        s["kind"] == "training-pool" && s["training_pool"]["training_pool_sha256"] == hash
            && s["training_pool"]["excluded"] == true
            && s["training_pool"]["held_out_pool_sha256"] == pool.to_hex()
    }).ok_or_else(|| invalid("the declared training pool has no clean hold-out check"))?;
    Ok(CheckedPool { pool, held, training_receipt: Digest::of(receipt.0.statement.as_bytes()) })
}

/// Staged messages of one tree file, verified against its digest.
pub(super) fn admission_messages(state: &State, name: &str, tree: Digest) -> io::Result<()> {
    let _lock = state.lock()?;
    let (p, pool, _) = HeldOut::open(state, name)?;
    let bytes = read_stdin(MAX_INPUT_BYTES)?;
    if Digest::of(&bytes) != tree {
        return Err(invalid(format!("standard input is not tree file {tree}")));
    }
    let found = admission::messages(&bytes).map_err(io::Error::other)?;
    let dir = p.dir.join("admission");
    ensure_dir(&dir)?;
    write_new(&dir.join(format!("messages-{tree}.json")), &serde_json::to_vec(&found).map_err(io::Error::other)?)?;
    p.record(state, &pool, "admission-messages", json!({"tree": tree, "messages": found.len()}))
}

/// A1 from a fresh secret seed, on `train` only once this pool's log shows
/// it checked against the hold-out with every held-out document excluded,
/// so the exam never reads them (docs/architecture/ADMISSION.md). It runs
/// once per training pool: a second seed could only fish for a pass (M8).
pub(super) fn admission_exam(state: &State, name: &str, train: Digest, trees: &[Digest]) -> io::Result<()> {
    let _lock = state.lock()?;
    let (p, pool, _) = HeldOut::open(state, name)?;
    let log = log::entries(&p.dir.join("log.jsonl"))?;
    let checked = log.iter().any(|(_, st)| {
        st["kind"] == "training-pool" && st["training_pool"]["training_pool_sha256"] == json!(train) && st["training_pool"]["excluded"] == true
    });
    if !checked {
        return Err(invalid(format!("training pool {train} has no passed check against the hold-out of {name}")));
    }
    if log.iter().any(|(_, st)| st["kind"] == "admission-exam" && st["admission_exam"]["training_pool"] == json!(train)) {
        return Err(invalid(format!("A1 already ran on training pool {train}; its signed report stands")));
    }
    let dir = p.dir.join("admission");
    let mut found = BTreeMap::new();
    for tree in trees {
        let staged = fs::read(dir.join(format!("messages-{tree}.json"))).map_err(|_| invalid(format!("tree file {tree} is not staged")))?;
        let messages: BTreeMap<String, String> = serde_json::from_slice(&staged).map_err(|e| invalid(e.to_string()))?;
        for (id, text) in messages {
            found.entry(id).or_insert(text);
        }
    }
    let runs = fs::read_dir(&dir)?.filter(|e| e.as_ref().is_ok_and(|e| e.file_name().to_string_lossy().starts_with("run-"))).count();
    let label = format!("run-{}", runs + 1);
    let run = dir.join(&label);
    ensure_dir(&run)?;
    let seed = getrandom::u64().map_err(|e| io::Error::other(format!("operating-system randomness: {e}")))?;
    write_new(&run.join("seed.json"), &serde_json::to_vec(&json!({"seed": seed})).map_err(io::Error::other)?)?;
    let scratch = tempfile::tempdir_in(&run)?;
    let input = BufReader::with_capacity(STDIN_BUFFER, io::stdin());
    let (report, ledger) = admission::admission_exam(input, train, trees, found, seed, scratch.path()).map_err(io::Error::other)?;
    write_new(&run.join("ledger.jsonl"), &ledger)?;
    let body = json!({
        "admission_exam": report,
        "run": label,
        "ledger_sha256": Digest::of(&ledger),
        "limitations": ["The seed, the items and the per-item ledger stay in the evaluator's state; the engine's thresholds come only from its committed policy and the reference sample drawn here."],
    });
    p.record(state, &pool, "admission-exam", body)
}
