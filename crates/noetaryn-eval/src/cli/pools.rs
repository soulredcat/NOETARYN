// SPDX-License-Identifier: Apache-2.0
//! Held-out pools in the state directory: `holdout` draws the hold-out from
//! an unsplit pool on standard input and keeps its text, `heldout-keys`
//! prints the identities the researcher may know, and `check-pool` checks a
//! training pool on standard input against it. Each pool has its own signed
//! log.

use std::fs;
use std::io::{self, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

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
    let summary = check(BufReader::with_capacity(STDIN_BUFFER, io::stdin()), &pool, &held, threads())?;
    if summary.training_pool_sha256 != train {
        return Err(invalid(format!("standard input carries pool {}, not {train}", summary.training_pool_sha256)));
    }
    let body = json!({"training_pool": summary, "seconds": started.elapsed().as_secs_f64()});
    p.record(state, &pool, "training-pool", body)
}

pub(super) fn pool_log(state: &State, name: &str) -> io::Result<()> {
    log::print_log(&HeldOut::at(state, name)?.dir.join("log.jsonl"))
}
