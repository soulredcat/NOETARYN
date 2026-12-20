// SPDX-License-Identifier: Apache-2.0
//! Conversation records, written only on request: JSON lines, a header with
//! the checkpoint, tokenizer, sampling and limits, then one line per turn.
//! A record file is created new, never overwritten.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_cognition::conversation::{RecordHeader, RecordTurn};
use serde::Serialize;

pub(super) fn unix_ms() -> io::Result<u64> {
    let time = SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?;
    u64::try_from(time.as_millis()).map_err(io::Error::other)
}

#[derive(Debug)]
pub struct Recorder {
    out: BufWriter<File>,
}

impl Recorder {
    pub fn create(path: &Path, header: &RecordHeader) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
        let mut r = Self { out: BufWriter::new(file) };
        r.line(header)?;
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        File::open(dir)?.sync_all()?;
        Ok(r)
    }

    /// Appends and syncs one record line.
    fn line(&mut self, value: &impl Serialize) -> io::Result<()> {
        serde_json::to_writer(&mut self.out, value).map_err(io::Error::other)?;
        self.out.write_all(b"\n")?;
        self.out.flush()?;
        self.out.get_ref().sync_data()
    }

    pub fn turn(&mut self, turn: &RecordTurn) -> io::Result<()> {
        self.line(turn)
    }
}
