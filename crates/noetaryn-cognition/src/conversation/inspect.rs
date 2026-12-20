// SPDX-License-Identifier: Apache-2.0
//! Stream and verify a private conversation record without returning its text
//! or sampling seed. A digest binds every byte, including line endings.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Read};

use noetaryn_store::identity::digest::StreamHasher;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use super::{RecordHeader, RecordTurn, Stop};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordSummary {
    pub record_sha256: Digest,
    pub record_bytes: u64,
    pub checkpoint_sha256: Digest,
    pub checkpoint_step: u64,
    pub tokenizer: Digest,
    pub context_tokens: Option<usize>,
    pub created_unix_ms: Option<u64>,
    pub last_recorded_unix_ms: Option<u64>,
    pub timestamps_complete: bool,
    pub timestamps_monotonic: bool,
    pub user_turns: u64,
    pub assistant_turns: u64,
    pub assistant_tokens: u64,
    pub complete_pairs: bool,
    pub stop_counts: BTreeMap<Stop, u64>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

struct Lines<R> {
    reader: R,
    buffer: Vec<u8>,
    limit: u64,
    hasher: StreamHasher,
}

impl<R: BufRead> Lines<R> {
    fn next(&mut self) -> io::Result<Option<&[u8]>> {
        self.buffer.clear();
        let n = (&mut self.reader).take(self.limit + 1).read_until(b'\n', &mut self.buffer)?;
        if n == 0 {
            return Ok(None);
        }
        if n as u64 > self.limit || self.buffer.last() != Some(&b'\n') {
            return Err(invalid("conversation record line exceeds its byte bound or is incomplete"));
        }
        self.hasher.update(&self.buffer);
        Ok(Some(&self.buffer))
    }
}

/// Checks schema, role order, declared reply bounds and all record bytes in
/// one streaming pass. A complete user line followed by EOF is reported as
/// an interrupted pair; an incomplete line is rejected.
pub fn inspect_record(reader: impl BufRead, max_line_bytes: usize) -> io::Result<RecordSummary> {
    visit_record(reader, max_line_bytes, |_| Ok(()))
}

/// Visits each structurally validated turn in file order. Consumers must
/// keep derived results provisional until the whole record verifies.
pub fn visit_record(reader: impl BufRead, max_line_bytes: usize, mut visitor: impl FnMut(&RecordTurn) -> io::Result<()>) -> io::Result<RecordSummary> {
    let limit = u64::try_from(max_line_bytes).map_err(io::Error::other)?;
    if limit == 0 || limit == u64::MAX {
        return Err(invalid("conversation record line limit must be finite and positive"));
    }
    let mut lines = Lines { reader, buffer: Vec::new(), limit, hasher: StreamHasher::new() };
    let header: RecordHeader = serde_json::from_slice(lines.next()?.ok_or_else(|| invalid("conversation record has no header"))?)
        .map_err(io::Error::other)?;
    header.validate()?;
    let mut user_turns = 0u64;
    let mut assistant_turns = 0u64;
    let mut assistant_tokens = 0u64;
    let mut timestamps_complete = header.created_unix_ms.is_some();
    let mut timestamps_monotonic = true;
    let mut last_timestamp = header.created_unix_ms;
    let mut stop_counts = BTreeMap::new();
    while let Some(bytes) = lines.next()? {
        let turn: RecordTurn = serde_json::from_slice(bytes).map_err(io::Error::other)?;
        let timestamp = match &turn {
            RecordTurn::User { text, recorded_unix_ms } if user_turns == assistant_turns && !text.trim().is_empty() => {
                user_turns += 1;
                *recorded_unix_ms
            }
            RecordTurn::Assistant { recorded_unix_ms, tokens, stop, seconds, .. } if user_turns == assistant_turns + 1 => {
                if *tokens > header.limits.max_new || !seconds.is_finite() || *seconds < 0.0 ||
                    header.context_tokens.is_some_and(|context| *tokens >= context) {
                    return Err(invalid("assistant record violates its declared reply bounds"));
                }
                assistant_turns += 1;
                assistant_tokens = assistant_tokens.checked_add(*tokens as u64).ok_or_else(|| invalid("reply token count overflows"))?;
                *stop_counts.entry(*stop).or_default() += 1;
                *recorded_unix_ms
            }
            _ => return Err(invalid("conversation record contains an invalid role sequence or empty user turn")),
        };
        visitor(&turn)?;
        match timestamp {
            Some(timestamp) => {
                timestamps_monotonic &= last_timestamp.is_none_or(|previous| timestamp >= previous);
                last_timestamp = Some(timestamp);
            }
            None => timestamps_complete = false,
        }
    }
    let (record_sha256, record_bytes) = lines.hasher.finish();
    Ok(RecordSummary { record_sha256, record_bytes, checkpoint_sha256: header.checkpoint_sha256,
        checkpoint_step: header.step, tokenizer: header.tokenizer, context_tokens: header.context_tokens,
        created_unix_ms: header.created_unix_ms, last_recorded_unix_ms: last_timestamp, timestamps_complete,
        timestamps_monotonic, user_turns, assistant_turns, assistant_tokens, complete_pairs: user_turns == assistant_turns, stop_counts })
}
