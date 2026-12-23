// SPDX-License-Identifier: Apache-2.0
//! Grounded conversations as a generated source for language training
//! (docs/evaluation/ACCEPTANCE.md): sessions over invented people in the
//! training family of names and wordings, each question framed by the
//! shared pipeline with the statements retrieved for it, and answered from
//! them or declined. The directory holds `conversations.jsonl`, one session
//! per line as `{"id", "turns"}` with alternating user and assistant turns,
//! which the data pipeline reads as a `generated` source, and
//! `grounded.json`, the configuration and the file's digest, never the seed.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::Path;

use noetaryn_cognition::answer::MEMORY_TOP;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::corpus::dataset::{put, FileDigest};
use crate::corpus::gates::{bio_world, people_of, replay, session, Event, Session, SessionConfig};
use crate::support::rng::Rng;
use crate::training::write_atomic;

pub const GROUNDED_FORMAT: &str = "noetaryn.grounded-conversations";
pub const GROUNDED_GENERATOR: &str = "noetaryn-grounded-3";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedData {
    pub sessions: usize,
    pub questions: usize,
    pub known: usize,
    pub absent: usize,
}

impl GroundedData {
    pub fn validate(&self) -> Result<(), String> {
        if self.sessions == 0 || self.questions == 0 || self.known == 0 || self.absent == 0 {
            return Err("grounded conversations need sessions, questions and known and absent people".into());
        }
        Ok(())
    }
}

/// The private seed of a grounded source.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedSeed {
    pub train: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedRecord {
    pub format: String,
    pub format_version: u32,
    pub generator_version: String,
    pub language: String,
    pub rights: String,
    pub memory_top: usize,
    pub config: GroundedData,
    pub files: BTreeMap<String, FileDigest>,
}

/// The turns of `session` as the chat runs them: each framed question and
/// its reply.
pub fn conversation(session: &Session) -> Vec<(&'static str, String)> {
    replay(session, MEMORY_TOP)
        .into_iter()
        .flat_map(|t| {
            let Event::Ask { reply, .. } = t.event else { unreachable!("replay frames only questions") };
            [("user", t.text), ("assistant", reply.clone())]
        })
        .collect()
}

/// Writes the grounded source's directory; returns its record.
pub fn write_grounded(c: &GroundedData, seed: u64, dir: &Path) -> io::Result<GroundedRecord> {
    c.validate().map_err(io::Error::other)?;
    fs::create_dir_all(dir)?;
    let mut rng = Rng::stream(seed, "grounded-train");
    let world = bio_world(&mut rng);
    let cfg = SessionConfig { known: c.known, absent: c.absent, questions: c.questions, held_out: false };
    let mut taken = BTreeSet::new();
    let mut lines = String::new();
    for n in 0..c.sessions {
        let known = people_of(&mut rng, &world, c.known, false, &mut taken);
        let absent = people_of(&mut rng, &world, c.absent, false, &mut taken);
        let turns: Vec<_> = conversation(&session(&mut rng, &world, &known, &absent, &cfg)).into_iter().map(|(role, text)| json!({"role": role, "text": text})).collect();
        lines.push_str(&json!({"id": format!("grounded-{n:07}"), "turns": turns}).to_string());
        lines.push('\n');
    }
    let mut files = BTreeMap::new();
    put(dir, "conversations.jsonl", lines.as_bytes(), &mut files)?;
    let record = GroundedRecord {
        format: GROUNDED_FORMAT.to_owned(),
        format_version: 1,
        generator_version: GROUNDED_GENERATOR.to_owned(),
        language: "en".to_owned(),
        rights: "generated locally by NOETARYN's grounded conversation generator from a private seed; no third-party content".to_owned(),
        memory_top: MEMORY_TOP,
        config: *c,
        files,
    };
    write_atomic(&dir.join("grounded.json"), &serde_json::to_vec_pretty(&record).map_err(io::Error::other)?)?;
    Ok(record)
}
