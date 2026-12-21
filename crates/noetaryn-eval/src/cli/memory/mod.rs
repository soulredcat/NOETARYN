// SPDX-License-Identifier: Apache-2.0
//! Independent B3 protocol custody and immutable registration.

use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use noetaryn_eval::custody::{check_private_dir, ensure_dir, invalid, write_new, State};

mod catalog;
mod ranking;
mod recall;
mod retention;
mod semantic;
mod semantic_recall;
mod procedure_transfer;
mod persistent_retention;

pub(super) use catalog::{declare_catalog_memory, score_catalog_memory};
pub(super) use ranking::{declare, score};
pub(super) use recall::{declare_catalog_recall, score_catalog_recall};
pub(super) use retention::{declare_retention, score_retention};
pub(super) use semantic::{declare_semantic_memory, score_semantic_memory};
pub(super) use semantic_recall::{declare_semantic_recall, score_semantic_recall};
pub(super) use procedure_transfer::{declare_procedure_transfer, score_procedure_transfer};
pub(super) use persistent_retention::{declare_persistent_retention, score_persistent_retention};

const MAX_EXAM_BYTES: u64 = 64 << 20;
const MAX_FROZEN_BINDING_BYTES: u64 = 8 << 20;

fn private_input(dir: &Path, filename: &str, limit: u64) -> io::Result<Vec<u8>> {
    check_private_dir(dir)?;
    let path = dir.join(filename);
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.uid() != fs::metadata(dir)?.uid() || metadata.mode() & 0o077 != 0 {
        return Err(invalid("memory evaluation input must be an examiner-owned private regular file"));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid("private memory evaluation input exceeds its byte limit"));
    }
    Ok(bytes)
}

/// Stage an examiner-provisioned immutable protocol after validation. A
/// partially created directory can be recovered, but another protocol's
/// files may never be adopted under the same name.
fn stage_binding(state: &State, name: &str, source: &str, filename: &str, limit: u64,
                 validate: impl FnOnce(&[u8]) -> io::Result<()>) -> io::Result<()> {
    let dir = state.protocol_dir(name)?;
    let path = dir.join(filename);
    if !path.exists() {
        let bytes = private_input(&state.root().join(source), &format!("{name}.json"), limit)?;
        validate(&bytes)?;
        ensure_dir(&state.root().join("protocols"))?;
        ensure_dir(&dir)?;
        let temporary = format!(".{filename}.tmp");
        for entry in fs::read_dir(&dir)? {
            if entry?.file_name() != temporary.as_str() {
                return Err(invalid("protocol name is already used"));
            }
        }
        write_new(&path, &bytes)?;
    }
    Ok(())
}
