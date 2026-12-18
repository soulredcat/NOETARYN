// SPDX-License-Identifier: Apache-2.0
//! A declared protocol's state: its signed log, exclusions and sealed exam.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self};
use std::path::PathBuf;

use noetaryn_eval::custody::{invalid, State};
use noetaryn_eval::exam::Exam;
use noetaryn_eval::protocol::Protocol;
use noetaryn_eval::sign::Envelope;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::*;

/// A declared protocol in the state directory.
pub(super) struct Declared {
    pub(super) dir: PathBuf,
    pub(super) protocol: Protocol,
    pub(super) sha256: String,
}

impl Declared {
    pub(super) fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = fs::read(dir.join("protocol.json")).map_err(|e| io::Error::new(e.kind(), format!("protocol {name} is not declared")))?;
        let protocol: Protocol = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        Ok(Self { dir, protocol, sha256: Digest::of(&bytes).to_hex() })
    }

    pub(super) fn log_path(&self) -> PathBuf {
        self.dir.join("log.jsonl")
    }

    pub(super) fn sealed(&self) -> bool {
        self.dir.join("sealed.json").exists()
    }

    pub(super) fn entries(&self) -> io::Result<Vec<(Envelope, Value)>> {
        log::entries(&self.log_path())
    }

    /// Signs `body` as the next statement of the protocol, appends it to the
    /// log and returns the envelope.
    pub(super) fn record(&self, state: &State, kind: &str, body: Value) -> io::Result<Envelope> {
        let subject = json!({"name": self.protocol.name, "sha256": self.sha256});
        log::record(state, &self.log_path(), kind, ("protocol", subject), body)
    }

    pub(super) fn exclusion_dir(&self) -> PathBuf {
        self.dir.join("exclusions")
    }

    pub(super) fn excluded(&self) -> io::Result<BTreeMap<String, PathBuf>> {
        let mut out = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(self.exclusion_dir()) {
            for e in entries {
                let path = e?.path();
                if let Some(sha) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".keys")) {
                    out.insert(sha.to_owned(), path);
                }
            }
        }
        Ok(out)
    }

    pub(super) fn exam(&self) -> io::Result<(Exam, String)> {
        let bytes = fs::read(self.dir.join("exam.json"))?;
        let exam: Exam = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        Ok((exam, Digest::of(&bytes).to_hex()))
    }
}
