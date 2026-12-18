// SPDX-License-Identifier: Apache-2.0
//! Signed, append-only statement logs: one per declared protocol and one per
//! held-out pool. Every statement names its subject, its sequence in the
//! log and the evaluator that signed it.

use std::fs;
use std::io;
use std::path::Path;

use noetaryn_eval::custody::{append_line, invalid, utc_now, State};
use noetaryn_eval::sign::{self, Envelope};
use serde_json::{json, Value};

use super::*;

/// The statements of a log, in order, with their parsed bodies.
pub(super) fn entries(log: &Path) -> io::Result<Vec<(Envelope, Value)>> {
    let text = match fs::read_to_string(log) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    text.lines()
        .map(|line| {
            let env: Envelope = serde_json::from_str(line).map_err(|e| invalid(format!("corrupt log: {e}")))?;
            let statement: Value = serde_json::from_str(&env.statement).map_err(|e| invalid(format!("corrupt log: {e}")))?;
            Ok((env, statement))
        })
        .collect()
}

/// Signs `body` as the next statement of `log` about `subject` (its key
/// and value: the protocol or the pool), appends it and returns it.
pub(super) fn record(state: &State, log: &Path, kind: &str, subject: (&str, Value), body: Value) -> io::Result<Envelope> {
    let sequence = entries(log)?.len() + 1;
    let mut statement = json!({
        "format": STATEMENT_FORMAT,
        "format_version": 1,
        "kind": kind,
        "sequence": sequence,
        "issued_utc": utc_now(),
        "evaluator": {
            "principal": sign::PRINCIPAL,
            "allowed_signers": sign::allowed_signers_line(&state.key_path())?,
            "binary_sha256": binary_sha256()?,
            "version": PROTOCOL_VERSION,
        },
    });
    if let (Value::Object(target), Value::Object(extra)) = (&mut statement, body) {
        target.insert(subject.0.to_owned(), subject.1);
        target.extend(extra);
    }
    let text = serde_json::to_string_pretty(&statement).map_err(io::Error::other)?;
    let env = sign::sign(&state.key_path(), &text)?;
    append_line(log, &serde_json::to_string(&env).map_err(io::Error::other)?)?;
    Ok(env)
}

/// Prints every statement of a log, one per line.
pub(super) fn print_log(log: &Path) -> io::Result<()> {
    let mut out = io::stdout().lock();
    for (env, _) in entries(log)? {
        serde_json::to_writer(&mut out, &env).map_err(io::Error::other)?;
        io::Write::write_all(&mut out, b"\n")?;
    }
    Ok(())
}
