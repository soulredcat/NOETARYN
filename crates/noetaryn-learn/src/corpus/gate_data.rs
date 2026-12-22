// SPDX-License-Identifier: Apache-2.0
//! On-disk layout of a gate dataset: the training side of a stage 7 gate,
//! drawn by the candidate from its own seeds while the evaluator draws the
//! exams from private ones with held-out wordings (ADR-017). The directory
//! holds `train.ntks`, `control-train.ntks` (the same documents with the
//! answers permuted among items of one task), `english-valid.txt`
//! (documents of a separate stream, one per line) and `gate.json` (the
//! configuration and file digests, never the seeds), the files a training
//! run reads from a synthetic dataset.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::corpus::dataset::{lines, put, shard_of, FileDigest};
use crate::corpus::gates::{dialogue, dialogue_segments, document, turn_item, turn_segments, Segment, TurnConfig, DIALOGUE_TASKS, TURN_TASKS};
use crate::corpus::tokenizer;
use crate::support::rng::Rng;
use crate::training::write_atomic;

pub const GATE_FORMAT: &str = "noetaryn.gate-dataset";
pub const GATE_GENERATOR: &str = "noetaryn-gates-1";

/// The working-state gate's training mixture: turn tasks with their story
/// turns drawn uniformly from 1 to `max_turns`, and dialogues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkingStateData {
    pub train_items: usize,
    pub valid_items: usize,
    pub max_turns: usize,
    pub events: usize,
    /// Turn items, per thousand, whose story and question share one turn.
    pub in_window_per_mille: u32,
    /// Items, per thousand, that are dialogues.
    pub dialogue_per_mille: u32,
}

impl WorkingStateData {
    pub fn validate(&self) -> Result<(), String> {
        if self.train_items == 0 || self.valid_items == 0 || self.max_turns == 0 || self.events < 3 {
            return Err("a working-state dataset needs items, turns and at least three events per turn".into());
        }
        if self.in_window_per_mille > 1000 || self.dialogue_per_mille > 1000 {
            return Err("shares are per thousand".into());
        }
        Ok(())
    }
}

/// The private seeds of a gate dataset: its items and its control.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateSeeds {
    pub train: u64,
    pub control: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateRecord {
    pub format: String,
    pub format_version: u32,
    pub gate: String,
    pub generator_version: String,
    pub tokenizer_sha256: String,
    pub language: String,
    pub rights: String,
    pub config: WorkingStateData,
    pub files: BTreeMap<String, FileDigest>,
}

/// One item: its task and segments.
pub(super) fn item(rng: &mut Rng, c: &WorkingStateData) -> (String, Vec<Segment>) {
    if rng.below(1000) < u64::from(c.dialogue_per_mille) {
        let task = DIALOGUE_TASKS[rng.index(DIALOGUE_TASKS.len())];
        return (format!("dialogue-{task:?}"), dialogue_segments(&dialogue(rng, task, false)));
    }
    let task = TURN_TASKS[rng.index(TURN_TASKS.len())];
    let in_window = rng.below(1000) < u64::from(c.in_window_per_mille);
    let turns = rng.range(1, c.max_turns as u64) as usize;
    let config = TurnConfig { turns, events: c.events, held_out: false, in_window };
    (format!("turns-{task:?}"), turn_segments(&turn_item(rng, task, config)))
}

/// The answers of every item permuted among the items of its task.
pub(super) fn control(items: &[(String, Vec<Segment>)], seed: u64) -> Vec<Vec<Segment>> {
    let mut pools: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (task, segments) in items {
        pools.entry(task).or_default().extend(segments.iter().map(|s| s.answer.clone()));
    }
    let mut rng = Rng::stream(seed, "working-state-control");
    for pool in pools.values_mut() {
        rng.shuffle(pool);
    }
    let mut next: BTreeMap<&str, usize> = BTreeMap::new();
    items
        .iter()
        .map(|(task, segments)| {
            let at = next.entry(task).or_default();
            let pool = &pools[task.as_str()];
            segments
                .iter()
                .map(|s| {
                    *at += 1;
                    Segment { context: s.context.clone(), answer: pool[*at - 1].clone() }
                })
                .collect()
        })
        .collect()
}

/// Writes the working-state gate's training directory; returns its record.
pub fn write_working_state(c: &WorkingStateData, seed: u64, control_seed: u64, dir: &Path) -> io::Result<GateRecord> {
    c.validate().map_err(io::Error::other)?;
    fs::create_dir_all(dir)?;
    let mut rng = Rng::stream(seed, "working-state-train");
    let items: Vec<(String, Vec<Segment>)> = (0..c.train_items).map(|_| item(&mut rng, c)).collect();
    let mut rng = Rng::stream(seed, "working-state-valid");
    let valid: Vec<String> = (0..c.valid_items).map(|_| document(&item(&mut rng, c).1)).collect();
    let train: Vec<String> = items.iter().map(|(_, s)| document(s)).collect();
    let shuffled: Vec<String> = control(&items, control_seed).iter().map(|s| document(s)).collect();
    let mut files = BTreeMap::new();
    put(dir, "train.ntks", &shard_of(&train)?, &mut files)?;
    put(dir, "control-train.ntks", &shard_of(&shuffled)?, &mut files)?;
    put(dir, "english-valid.txt", &lines(&valid), &mut files)?;
    let record = GateRecord {
        format: GATE_FORMAT.to_owned(),
        format_version: 1,
        gate: "working-state".to_owned(),
        generator_version: GATE_GENERATOR.to_owned(),
        tokenizer_sha256: tokenizer::digest().to_hex(),
        language: "en".to_owned(),
        rights: "generated locally by the stage 7 gate generators from private seeds; no third-party content".to_owned(),
        config: *c,
        files,
    };
    write_atomic(&dir.join("gate.json"), &serde_json::to_vec_pretty(&record).map_err(io::Error::other)?)?;
    Ok(record)
}

/// Reads a gate record and checks every listed file against its digest.
pub fn open(dir: &Path) -> io::Result<GateRecord> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let rec: GateRecord = serde_json::from_slice(&fs::read(dir.join("gate.json"))?).map_err(|e| bad(e.to_string()))?;
    if rec.format != GATE_FORMAT || rec.format_version != 1 || rec.tokenizer_sha256 != tokenizer::digest().to_hex() {
        return Err(bad("gate.json: unsupported gate dataset".into()));
    }
    rec.config.validate().map_err(bad)?;
    for (name, want) in &rec.files {
        let (digest, bytes) = Digest::of_reader(&mut fs::File::open(dir.join(name))?, 1 << 20)?;
        if digest.to_hex() != want.sha256 || bytes != want.bytes {
            return Err(bad(format!("{name}: content does not match gate.json")));
        }
    }
    Ok(rec)
}
