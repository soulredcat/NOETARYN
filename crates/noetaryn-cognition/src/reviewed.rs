// SPDX-License-Identifier: Apache-2.0
//! Shared identities and validation for source-bound memory records.

use std::io;
use std::str::FromStr;

use noetaryn_store::identity::digest::StreamHasher;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySource {
    pub manifest: Digest,
    pub object: Digest,
}

/// An explicit human assessment of a record's support, independent of
/// permission to retain it. Verification by a cognitive mechanism is future work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStatus {
    Supported,
    Uncertain,
    Disputed,
}

impl ReviewStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Uncertain => "uncertain",
            Self::Disputed => "disputed",
        }
    }
}

impl FromStr for ReviewStatus {
    type Err = io::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Self::Supported, Self::Uncertain, Self::Disputed].into_iter().find(|v| v.as_str() == s)
            .ok_or_else(|| invalid("review status must be supported, uncertain or disputed"))
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn check_text(text: &str, max: usize) -> io::Result<()> {
    if text.is_empty() || text.len() > max || text != text.trim() || text.chars().any(char::is_control) {
        return Err(invalid("memory labels and scope must be nonempty, bounded, trimmed text without control characters"));
    }
    Ok(())
}

pub(crate) fn identified(domain: &[u8], bytes: &[u8]) -> Digest {
    let mut hasher = StreamHasher::new();
    hasher.update(domain);
    hasher.update(bytes);
    hasher.finish().0
}

pub(crate) fn check_sources(sources: &[MemorySource]) -> io::Result<()> {
    if !(1..=32).contains(&sources.len()) || !sources.windows(2).all(|w| w[0] < w[1]) {
        return Err(invalid("memory record needs 1..=32 distinct, ordered source references"));
    }
    Ok(())
}
