// SPDX-License-Identifier: Apache-2.0
//! Constructing, validating, encoding and decoding manifests; identity is
//! the SHA-256 of the exact encoded bytes.

use std::collections::BTreeMap;

use crate::identity::canonical::{self, MAX_SAFE_INTEGER};
use crate::identity::digest::Digest;

use super::*;

impl Manifest {
    /// Builds a single-document manifest from caller data. Parents are sorted
    /// and deduplicated; reserved roles and attributes are rejected.
    pub fn new(
        kind: ManifestKind,
        mut parent_digests: Vec<Digest>,
        object_references: Vec<ObjectRef>,
        attributes: BTreeMap<String, String>,
    ) -> Result<Self, ManifestError> {
        parent_digests.sort_unstable();
        parent_digests.dedup();
        for r in &object_references {
            check_user_role(&r.role)?;
        }
        check_user_attributes(&attributes)?;
        let m = Self {
            format: MANIFEST_FORMAT.to_owned(),
            format_version: MANIFEST_FORMAT_VERSION,
            kind,
            parent_digests,
            object_references,
            attributes,
        };
        m.validate()?;
        Ok(m)
    }

    /// True when the entries point to child segment manifests.
    pub fn is_segmented(&self) -> bool {
        self.object_references.first().is_some_and(|r| r.role == SEGMENT_ROLE)
    }

    pub fn segment_level(&self) -> Option<u32> {
        self.attributes.get(ATTR_SEGMENT_LEVEL).and_then(|v| v.parse().ok())
    }

    /// Structural validation shared by encode and decode.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.format != MANIFEST_FORMAT || self.format_version != MANIFEST_FORMAT_VERSION {
            return invalid(format!("unsupported format {:?} v{}", self.format, self.format_version));
        }
        if self.parent_digests.len() > MAX_PARENTS {
            return invalid("too many parents");
        }
        if !self.parent_digests.windows(2).all(|w| w[0] < w[1]) {
            return invalid("parent_digests must be strictly sorted and unique");
        }
        let n = self.object_references.len();
        if n == 0 || n > MAX_ENTRIES {
            return invalid(format!("object_references must hold 1..={MAX_ENTRIES} entries, got {n}"));
        }
        let segmented = self.is_segmented();
        for r in &self.object_references {
            if r.bytes > MAX_SAFE_INTEGER {
                return invalid("object size exceeds 2^53-1");
            }
            if segmented != (r.role == SEGMENT_ROLE) {
                return invalid("segment references and leaf objects cannot be mixed in one manifest");
            }
            if !segmented && (!valid_role(&r.role) || r.role.starts_with(RESERVED_PREFIX)) {
                return invalid(format!("invalid role {:?}", r.role));
            }
        }
        if self.attributes.len() > MAX_ATTRIBUTES {
            return invalid("too many attributes");
        }
        for (k, v) in &self.attributes {
            if !valid_attribute_key(k) || v.len() > MAX_ATTRIBUTE_VALUE_BYTES {
                return invalid(format!("invalid attribute {k:?}"));
            }
            if k.starts_with(RESERVED_PREFIX)
                && ![ATTR_SEGMENT_LEVEL, ATTR_LEAF_COUNT, ATTR_LEAF_BYTES].contains(&k.as_str())
            {
                return invalid(format!("unknown reserved attribute {k:?}"));
            }
        }
        if let Some(level) = self.attributes.get(ATTR_SEGMENT_LEVEL) {
            let ok = level.parse::<u32>().is_ok_and(|l| l >= 1 && l.to_string() == *level);
            if !ok || !self.parent_digests.is_empty() || (level != "1") != segmented {
                return invalid("inconsistent segment manifest");
            }
        }
        if self.kind == ManifestKind::Episode &&
            (self.parent_digests.len() != 1 || self.attributes.get("format").map(String::as_str) != Some("noetaryn.episode/1") ||
                !["checkpoint", "tokenizer"].into_iter().all(|key| self.attributes.get(key).is_some_and(|value| Digest::parse_hex(value).is_ok())) ||
                self.object_references.len() != 2 || self.object_references[0].role != "conversation.jsonl" ||
                self.object_references[1].role != "summary.json" || self.object_references.iter().any(|r| r.bytes == 0)) {
            return invalid("episode manifest needs a checkpoint parent, checkpoint and tokenizer identities, and ordered record and summary objects");
        }
        // Both reviewed memory formats bind one canonical record and its
        // explicitly named source/revision parents.
        if let Some(format) = match self.kind {
            ManifestKind::Semantic => Some("noetaryn.semantic/1"),
            ManifestKind::Procedure => Some("noetaryn.procedure/1"),
            _ => None,
        } {
            if self.parent_digests.is_empty() || self.attributes.get("format").map(String::as_str) != Some(format) ||
                self.object_references.len() != 1 || self.object_references[0].role != "record.json" || self.object_references[0].bytes == 0 {
                return invalid(format!("{} manifest needs provenance parents and one record object", self.kind.as_str()));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<EncodedManifest, ManifestError> {
        self.validate()?;
        let bytes = canonical::to_canonical_vec(self)?;
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(ManifestError::TooLarge(bytes.len()));
        }
        let digest = Digest::of(&bytes);
        Ok(EncodedManifest { manifest: self.clone(), bytes, digest })
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ManifestError> {
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(ManifestError::TooLarge(bytes.len()));
        }
        let m: Manifest = canonical::from_canonical_slice(bytes)?;
        m.validate()?;
        Ok(m)
    }

    /// Decodes and checks that the bytes hash to `expected`.
    pub fn decode_verified(bytes: &[u8], expected: &Digest) -> Result<Self, ManifestError> {
        let actual = Digest::of(bytes);
        if actual != *expected {
            return Err(ManifestError::DigestMismatch { expected: *expected, actual });
        }
        Self::decode(bytes)
    }
}

impl EncodedManifest {
    pub fn decode(bytes: Vec<u8>) -> Result<Self, ManifestError> {
        let manifest = Manifest::decode(&bytes)?;
        let digest = Digest::of(&bytes);
        Ok(Self { manifest, bytes, digest })
    }

    /// Reference to this manifest when it is used as a child segment.
    pub fn as_segment_ref(&self) -> ObjectRef {
        ObjectRef { role: SEGMENT_ROLE.to_owned(), sha256: self.digest, bytes: self.bytes.len() as u64 }
    }
}
