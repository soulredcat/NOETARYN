// SPDX-License-Identifier: Apache-2.0
//! Statement constants, input limits and shared helpers.

use std::fs;
use std::io::{self, Read, Write};

use noetaryn_eval::custody::invalid;
use noetaryn_store::Digest;

pub(super) const STATEMENT_FORMAT: &str = "noetaryn.evaluator-statement";
pub(super) const PROTOCOL_VERSION: &str = concat!("noetaryn-evaluator/", env!("CARGO_PKG_VERSION"));
pub(super) const CONVERSATION_SCORE_RECEIPT_VERSION: u32 = 2;
pub(super) const MAX_PROTOCOL_BYTES: u64 = 1 << 20;
pub(super) const MAX_INPUT_BYTES: u64 = 1 << 40;

pub(super) fn read_stdin(limit: u64) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    io::stdin().lock().take(limit + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return Err(invalid(format!("standard input exceeds {limit} bytes")));
    }
    if buf.is_empty() {
        return Err(invalid("nothing on standard input"));
    }
    Ok(buf)
}

pub(super) fn print_json(v: &impl serde::Serialize) -> io::Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, v).map_err(io::Error::other)?;
    out.write_all(b"\n")
}

pub(super) fn binary_sha256() -> io::Result<String> {
    let (d, _) = Digest::of_reader(&mut fs::File::open("/proc/self/exe")?, 1 << 20)?;
    Ok(d.to_hex())
}

pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}
