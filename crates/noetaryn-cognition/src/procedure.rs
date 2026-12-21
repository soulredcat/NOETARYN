// SPDX-License-Identifier: Apache-2.0
//! Reviewed procedural knowledge: ordered instructions with applicability,
//! expected outcomes and source lineage. The format carries no execution grant.

use std::io;

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::reviewed::{check_sources, check_text, identified, invalid, MemorySource};
use crate::semantic::concept_identity;

pub const PROCEDURAL_COMPONENT: &str = "procedural-memory";
pub const PROCEDURE_FORMAT: &str = "noetaryn.procedure-record";
pub const MAX_PROCEDURE_BYTES: u64 = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureRecord {
    pub format: String,
    pub format_version: u32,
    pub task: String,
    pub skill: String,
    pub applicability: String,
    pub steps: Vec<String>,
    pub expected_result: String,
    pub observed_unix_ms: u64,
    pub sources: Vec<MemorySource>,
    pub supersedes: Option<Digest>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcedureIdentities {
    pub task: Digest,
    pub scope: Digest,
}

fn check_instruction(text: &str, max: usize) -> io::Result<()> {
    if text.is_empty() || text.len() > max || text != text.trim() ||
        text.chars().any(|ch| ch.is_control() && ch != '\n' && ch != '\t') {
        return Err(invalid("procedural instructions require bounded, trimmed, nonempty text"));
    }
    Ok(())
}

impl ProcedureRecord {
    pub fn parse(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() as u64 > MAX_PROCEDURE_BYTES {
            return Err(invalid("procedural record exceeds its size limit"));
        }
        let mut record: Self = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
        record.sources.sort_unstable();
        record.validate()?;
        Ok(record)
    }

    fn validate(&self) -> io::Result<()> {
        if self.format != PROCEDURE_FORMAT || self.format_version != 1 {
            return Err(invalid("unsupported procedural record format"));
        }
        check_text(&self.task, 512)?;
        check_text(&self.skill, 512)?;
        check_instruction(&self.applicability, 8192)?;
        check_instruction(&self.expected_result, 8192)?;
        if !(1..=64).contains(&self.steps.len()) || self.observed_unix_ms > canonical::MAX_SAFE_INTEGER {
            return Err(invalid("invalid procedural step count or observation time"));
        }
        for step in &self.steps {
            check_instruction(step, 4096)?;
        }
        check_sources(&self.sources)
    }

    pub fn canonical_bytes(&self) -> io::Result<Vec<u8>> {
        self.validate()?;
        let bytes = canonical::to_canonical_vec(self).map_err(|e| invalid(e.to_string()))?;
        if bytes.len() as u64 > MAX_PROCEDURE_BYTES {
            return Err(invalid("canonical procedural record exceeds its size limit"));
        }
        Ok(bytes)
    }

    pub fn decode_verified(bytes: &[u8], expected: Digest) -> io::Result<Self> {
        if bytes.len() as u64 > MAX_PROCEDURE_BYTES || Digest::of(bytes) != expected {
            return Err(invalid("procedural record size or digest mismatch"));
        }
        let record: Self = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
        if record.canonical_bytes()? != bytes {
            return Err(invalid("procedural record is not canonical"));
        }
        Ok(record)
    }

    /// The task identity uses the common concept representation. The scope
    /// binds the skill and applicability, allowing explicit revisions to
    /// instructions or expected outcomes within precisely that scope.
    pub fn identities(&self) -> io::Result<ProcedureIdentities> {
        self.validate()?;
        let scope = canonical::to_canonical_vec(&(&self.task, &self.skill, &self.applicability))
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ProcedureIdentities { task: concept_identity(&self.task)?,
            scope: identified(b"noetaryn.procedure-scope/1\0", &scope) })
    }
}
