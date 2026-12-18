// SPDX-License-Identifier: Apache-2.0
//! Conversation records, written only on request: JSON lines, a header with
//! the checkpoint, tokenizer, sampling and limits, then one line per turn.
//! A record file is created new, never overwritten.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use serde_json::Value;

#[derive(Debug)]
pub struct Recorder {
    out: BufWriter<File>,
}

impl Recorder {
    pub fn create(path: &Path, header: &Value) -> io::Result<Self> {
        let mut r = Self { out: BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?) };
        r.line(header)?;
        Ok(r)
    }

    /// Appends `value` as one line, flushed to the file.
    pub fn line(&mut self, value: &Value) -> io::Result<()> {
        serde_json::to_writer(&mut self.out, value).map_err(io::Error::other)?;
        self.out.write_all(b"\n")?;
        self.out.flush()
    }
}
