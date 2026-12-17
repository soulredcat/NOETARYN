// SPDX-License-Identifier: Apache-2.0
//! Statements signed with OpenSSH signatures (SSHSIG, Ed25519).
//!
//! OpenSSH's `ssh-keygen -Y` is the mature, widely deployed implementation of
//! the format, so anyone can check a receipt with standard tools and an
//! allowed-signers line, without NOETARYN code:
//!
//! ```text
//! jq -j .statement receipt.json > statement.json
//! jq -j .signature receipt.json > statement.json.sig
//! ssh-keygen -Y verify -f allowed_signers -I noetaryn-evaluator \
//!   -n noetaryn-evaluation -s statement.json.sig < statement.json
//! ```

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::custody::invalid;

/// Signature namespace: a signature made for evaluation statements is not
/// valid for any other purpose.
pub const NAMESPACE: &str = "noetaryn-evaluation";
/// Identity of the evaluator in allowed-signers files.
pub const PRINCIPAL: &str = "noetaryn-evaluator";
/// Absolute path, so the program run never depends on `PATH`.
pub const SSH_KEYGEN: &str = "/usr/bin/ssh-keygen";

pub const ENVELOPE_FORMAT: &str = "noetaryn.signed-statement";

/// A statement (the exact signed bytes, JSON text) and its signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub format: String,
    pub format_version: u32,
    pub statement: String,
    pub signature: String,
}

fn run(cmd: &mut Command, stdin: &[u8]) -> io::Result<Vec<u8>> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let mut input = child.stdin.take().ok_or_else(|| io::Error::other("no stdin"))?;
    input.write_all(stdin)?;
    drop(input);
    let mut out = Vec::new();
    child.stdout.take().ok_or_else(|| io::Error::other("no stdout"))?.read_to_end(&mut out)?;
    let mut err = String::new();
    child.stderr.take().ok_or_else(|| io::Error::other("no stderr"))?.read_to_string(&mut err)?;
    let status = child.wait()?;
    if status.success() {
        Ok(out)
    } else {
        Err(io::Error::other(format!("ssh-keygen failed ({status}): {}", err.trim())))
    }
}

/// Generates the Ed25519 signing key at `key` (and `key.pub`). The key has
/// no passphrase: its protection is the evaluator account's 0700 directory.
pub fn generate_key(key: &Path) -> io::Result<()> {
    if key.exists() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "the evaluator key already exists"));
    }
    let key_str = key.to_str().ok_or_else(|| invalid("non-UTF-8 key path"))?;
    run(Command::new(SSH_KEYGEN).args(["-q", "-t", "ed25519", "-N", "", "-C", PRINCIPAL, "-f", key_str]), b"")?;
    Ok(())
}

/// The allowed-signers line for the public key at `key.pub`.
pub fn allowed_signers_line(key: &Path) -> io::Result<String> {
    let text = fs::read_to_string(key.with_extension("pub"))?;
    let mut parts = text.split_whitespace();
    let (kind, blob) = (parts.next(), parts.next());
    match (kind, blob) {
        (Some(kind @ "ssh-ed25519"), Some(blob)) => Ok(format!("{PRINCIPAL} namespaces=\"{NAMESPACE}\" {kind} {blob}")),
        _ => Err(invalid("unexpected public key format")),
    }
}

/// Signs `statement` with the key at `key`.
pub fn sign(key: &Path, statement: &str) -> io::Result<Envelope> {
    let key_str = key.to_str().ok_or_else(|| invalid("non-UTF-8 key path"))?;
    let sig = run(Command::new(SSH_KEYGEN).args(["-Y", "sign", "-f", key_str, "-n", NAMESPACE]), statement.as_bytes())?;
    let signature = String::from_utf8(sig).map_err(|_| invalid("signature is not text"))?;
    Ok(Envelope { format: ENVELOPE_FORMAT.into(), format_version: 1, statement: statement.to_owned(), signature })
}

/// Checks `envelope` against an allowed-signers file. Returns the parsed
/// statement.
pub fn verify(allowed_signers: &Path, envelope: &Envelope) -> io::Result<serde_json::Value> {
    if envelope.format != ENVELOPE_FORMAT || envelope.format_version != 1 {
        return Err(invalid("not a signed NOETARYN statement"));
    }
    let dir = tempfile::tempdir()?;
    let sig = dir.path().join("statement.sig");
    fs::write(&sig, envelope.signature.as_bytes())?;
    let signers = allowed_signers.to_str().ok_or_else(|| invalid("non-UTF-8 path"))?;
    let sig_str = sig.to_str().ok_or_else(|| invalid("non-UTF-8 path"))?;
    run(
        Command::new(SSH_KEYGEN).args(["-Y", "verify", "-f", signers, "-I", PRINCIPAL, "-n", NAMESPACE, "-s", sig_str]),
        envelope.statement.as_bytes(),
    )
    .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, format!("signature check failed: {e}")))?;
    serde_json::from_str(&envelope.statement).map_err(|e| invalid(format!("statement is not JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify_with_openssh() {
        if !Path::new(SSH_KEYGEN).exists() {
            eprintln!("skipping: {SSH_KEYGEN} not installed");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("evaluator");
        generate_key(&key).unwrap();
        assert!(generate_key(&key).is_err(), "never replaces a key");
        let signers = dir.path().join("allowed_signers");
        fs::write(&signers, allowed_signers_line(&key).unwrap() + "\n").unwrap();
        let env = sign(&key, "{\"metric\":0.5}").unwrap();
        assert_eq!(verify(&signers, &env).unwrap()["metric"], 0.5);

        let mut forged = env.clone();
        forged.statement = "{\"metric\":0.9}".into();
        assert!(verify(&signers, &forged).is_err(), "changed statement");

        let other = dir.path().join("other");
        generate_key(&other).unwrap();
        let foreign = sign(&other, &env.statement).unwrap();
        assert!(verify(&signers, &foreign).is_err(), "unknown key");
    }
}
