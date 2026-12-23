// SPDX-License-Identifier: Apache-2.0
//! Immutable semantic statements and concept identities. A record describes
//! an observation and its sources; its review and access are catalog decisions.

use std::io;

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use noetaryn_verify::time::Interval;
use serde::{Deserialize, Serialize};

use crate::reviewed::{check_sources, check_text, identified, invalid};
pub use crate::reviewed::MemorySource as SemanticSource;

pub const SEMANTIC_COMPONENT: &str = "semantic-memory";
pub const SEMANTIC_FORMAT: &str = "noetaryn.semantic-record";
pub const MAX_SEMANTIC_RECORD_BYTES: u64 = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticRecord {
    pub format: String,
    pub format_version: u32,
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub context: String,
    pub observed_unix_ms: u64,
    pub valid_from_unix_ms: Option<u64>,
    pub valid_until_unix_ms: Option<u64>,
    pub sources: Vec<SemanticSource>,
    pub supersedes: Option<Digest>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticIdentities {
    pub subject: Digest,
    pub relation: Digest,
    pub object: Digest,
    pub scope: Digest,
}

/// Exact, case-sensitive concept identity; equivalence of different labels
/// requires separately reviewed relationships.
pub fn concept_identity(label: &str) -> io::Result<Digest> {
    check_text(label, 512)?;
    Ok(identified(b"noetaryn.concept/1\0", label.as_bytes()))
}

impl SemanticRecord {
    /// Read an operator-supplied JSON record and canonicalize source order.
    /// A duplicate source is refused rather than counted twice.
    pub fn parse(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() as u64 > MAX_SEMANTIC_RECORD_BYTES {
            return Err(invalid("semantic record exceeds its size limit"));
        }
        let mut record: Self = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
        record.sources.sort_unstable();
        record.validate()?;
        Ok(record)
    }

    /// The half-open interval over which the statement holds.
    pub fn validity(&self) -> io::Result<Interval> {
        Interval::of_unix_ms(self.valid_from_unix_ms, self.valid_until_unix_ms).ok_or_else(|| invalid("invalid semantic validity interval"))
    }

    fn validate(&self) -> io::Result<()> {
        if self.format != SEMANTIC_FORMAT || self.format_version != 1 {
            return Err(invalid("unsupported semantic record format"));
        }
        for label in [&self.subject, &self.relation, &self.object] {
            check_text(label, 512)?;
        }
        check_text(&self.context, 8192)?;
        if [Some(self.observed_unix_ms), self.valid_from_unix_ms, self.valid_until_unix_ms]
            .into_iter().flatten().any(|ms| ms > canonical::MAX_SAFE_INTEGER) ||
            self.valid_from_unix_ms.zip(self.valid_until_unix_ms).is_some_and(|(from, until)| from >= until) {
            return Err(invalid("invalid semantic observation time or half-open validity interval"));
        }
        check_sources(&self.sources)
    }

    pub fn canonical_bytes(&self) -> io::Result<Vec<u8>> {
        self.validate()?;
        let bytes = canonical::to_canonical_vec(self).map_err(|e| invalid(e.to_string()))?;
        if bytes.len() as u64 > MAX_SEMANTIC_RECORD_BYTES {
            return Err(invalid("canonical semantic record exceeds its size limit"));
        }
        Ok(bytes)
    }

    pub fn decode_verified(bytes: &[u8], expected: Digest) -> io::Result<Self> {
        if bytes.len() as u64 > MAX_SEMANTIC_RECORD_BYTES || Digest::of(bytes) != expected {
            return Err(invalid("semantic record size or digest mismatch"));
        }
        let record: Self = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
        if record.canonical_bytes()? != bytes {
            return Err(invalid("semantic record is not canonical"));
        }
        Ok(record)
    }

    /// Revision scope excludes the asserted object and sources. Different
    /// subjects, predicates, contexts or temporal scopes stay distinct.
    pub fn identities(&self) -> io::Result<SemanticIdentities> {
        self.validate()?;
        let scope = canonical::to_canonical_vec(&(&self.subject, &self.relation, &self.context,
            self.valid_from_unix_ms, self.valid_until_unix_ms)).map_err(|e| invalid(e.to_string()))?;
        Ok(SemanticIdentities { subject: concept_identity(&self.subject)?, relation: concept_identity(&self.relation)?,
            object: concept_identity(&self.object)?, scope: identified(b"noetaryn.semantic-scope/1\0", &scope) })
    }
}
