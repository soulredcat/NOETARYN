// SPDX-License-Identifier: Apache-2.0
//! `verify`: checks signed statements against an allowed-signers file,
//! without evaluator privileges.

use std::fs;
use std::io::{self};
use std::path::PathBuf;

use noetaryn_eval::custody::invalid;
use noetaryn_eval::sign::{self, Envelope};
use serde_json::json;

use super::*;

/// Verifies files holding one envelope (pretty JSON) or one envelope per line.
pub(super) fn verify(allowed_signers: &std::path::Path, files: &[PathBuf]) -> io::Result<()> {
    if files.is_empty() {
        return Err(invalid("name at least one file"));
    }
    let mut results = Vec::new();
    for file in files {
        let text = fs::read_to_string(file)?;
        let envelopes: Vec<Envelope> = match serde_json::from_str::<Envelope>(&text) {
            Ok(env) => vec![env],
            Err(_) => text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).map_err(|e| invalid(format!("{}: {e}", file.display()))))
                .collect::<io::Result<_>>()?,
        };
        for env in envelopes {
            let st = sign::verify(allowed_signers, &env)?;
            results.push(json!({
                "file": file,
                "kind": st["kind"],
                "protocol": st.get("protocol"),
                "pool": st.get("pool"),
                "sequence": st["sequence"],
                "role": st.get("role"),
                "label": st.get("label"),
                "verified": true,
            }));
        }
    }
    print_json(&results)
}
