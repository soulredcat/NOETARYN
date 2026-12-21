// SPDX-License-Identifier: Apache-2.0
//! Manifest kinds, object references, errors and the validation rules for
//! roles and attributes.

use std::collections::BTreeMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::identity::canonical::CanonicalError;
use crate::identity::digest::Digest;

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ManifestKind {
    Dataset,
    Tokenizer,
    Tokens,
    Checkpoint,
    Experiment,
    Evaluation,
    Episode,
    Semantic,
    Procedure,
}

impl ManifestKind {
    pub const ALL: [ManifestKind; 9] = [
        Self::Dataset,
        Self::Tokenizer,
        Self::Tokens,
        Self::Checkpoint,
        Self::Experiment,
        Self::Evaluation,
        Self::Episode,
        Self::Semantic,
        Self::Procedure,
    ];

    /// Matches the `kind` CHECK constraint of the PostgreSQL catalog.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dataset => "dataset",
            Self::Tokenizer => "tokenizer",
            Self::Tokens => "tokens",
            Self::Checkpoint => "checkpoint",
            Self::Experiment => "experiment",
            Self::Evaluation => "evaluation",
            Self::Episode => "episode",
            Self::Semantic => "semantic",
            Self::Procedure => "procedure",
        }
    }
}

impl FromStr for ManifestKind {
    type Err = ManifestError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| ManifestError::Invalid(format!("unknown manifest kind {s:?}")))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectRef {
    pub role: String,
    pub sha256: Digest,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub format_version: u32,
    pub kind: ManifestKind,
    pub parent_digests: Vec<Digest>,
    pub object_references: Vec<ObjectRef>,
    pub attributes: BTreeMap<String, String>,
}

/// A validated manifest together with its exact stored bytes and identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedManifest {
    pub manifest: Manifest,
    pub bytes: Vec<u8>,
    pub digest: Digest,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("invalid manifest: {0}")]
    Invalid(String),
    #[error("manifest encoding: {0}")]
    Canonical(#[from] CanonicalError),
    #[error("manifest is {0} bytes; limit is {MAX_MANIFEST_BYTES}")]
    TooLarge(usize),
    #[error("manifest digest mismatch: expected {expected}, got {actual}")]
    DigestMismatch { expected: Digest, actual: Digest },
}

pub(super) fn invalid<T>(msg: impl Into<String>) -> Result<T, ManifestError> {
    Err(ManifestError::Invalid(msg.into()))
}

pub(super) fn valid_token(s: &str, max: usize, extra: &[u8]) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= max
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || extra.contains(c))
}

pub(super) fn valid_role(role: &str) -> bool {
    valid_token(role, 128, b"._/-")
}

pub(super) fn valid_attribute_key(key: &str) -> bool {
    valid_token(key, 64, b"._-")
}

/// Leaf roles and attribute keys chosen by callers may not use the reserved
/// `noetaryn.` namespace.
pub(super) fn check_user_role(role: &str) -> Result<(), ManifestError> {
    if !valid_role(role) || role.starts_with(RESERVED_PREFIX) {
        return invalid(format!("role {role:?} must match [a-z0-9][a-z0-9._/-]{{0,127}} outside the noetaryn. namespace"));
    }
    Ok(())
}

pub(super) fn check_user_attributes(attributes: &BTreeMap<String, String>) -> Result<(), ManifestError> {
    if let Some(k) = attributes.keys().find(|k| k.starts_with(RESERVED_PREFIX)) {
        return invalid(format!("attribute key {k:?} is reserved"));
    }
    Ok(())
}
