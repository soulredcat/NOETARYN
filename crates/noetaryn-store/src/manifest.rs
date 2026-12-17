// SPDX-License-Identifier: Apache-2.0
//! Manifest format v1 (`noetaryn.manifest`).
//!
//! A manifest is an RFC 8785 canonical JSON document stored as a CAS object; its
//! identity is the SHA-256 of those exact bytes. Each manifest holds at most
//! [`MAX_ENTRIES`] object references. Larger sets are built as a Merkle tree of
//! *segment* manifests (the pattern used by git trees, OCI image indexes and
//! Apache Iceberg manifest lists): two levels address 4.3e9 objects, three
//! levels 2.8e14, with no format change. Readers pin the root digest; every
//! segment is immutable and verified by digest when loaded.

use std::collections::BTreeMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::canonical::{self, CanonicalError, MAX_SAFE_INTEGER};
use crate::digest::Digest;

pub const MANIFEST_FORMAT: &str = "noetaryn.manifest";
pub const MANIFEST_FORMAT_VERSION: u32 = 1;
/// Maximum object references in one manifest document.
pub const MAX_ENTRIES: usize = 65_536;
/// Maximum encoded size of one manifest document.
pub const MAX_MANIFEST_BYTES: usize = 32 << 20;
pub const MAX_PARENTS: usize = 1_024;
pub const MAX_ATTRIBUTES: usize = 256;
pub const MAX_ATTRIBUTE_VALUE_BYTES: usize = 4_096;
/// Role of an entry that points to a child segment manifest.
pub const SEGMENT_ROLE: &str = "noetaryn.segment";
pub const ATTR_SEGMENT_LEVEL: &str = "noetaryn.segment_level";
pub const ATTR_LEAF_COUNT: &str = "noetaryn.leaf_count";
pub const ATTR_LEAF_BYTES: &str = "noetaryn.leaf_bytes";
const RESERVED_PREFIX: &str = "noetaryn.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ManifestKind {
    Dataset,
    Tokenizer,
    Tokens,
    Checkpoint,
    Experiment,
    Evaluation,
}

impl ManifestKind {
    pub const ALL: [ManifestKind; 6] = [
        Self::Dataset,
        Self::Tokenizer,
        Self::Tokens,
        Self::Checkpoint,
        Self::Experiment,
        Self::Evaluation,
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

fn invalid<T>(msg: impl Into<String>) -> Result<T, ManifestError> {
    Err(ManifestError::Invalid(msg.into()))
}

fn valid_token(s: &str, max: usize, extra: &[u8]) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= max
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || extra.contains(c))
}

fn valid_role(role: &str) -> bool {
    valid_token(role, 128, b"._/-")
}

fn valid_attribute_key(key: &str) -> bool {
    valid_token(key, 64, b"._-")
}

/// Leaf roles and attribute keys chosen by callers may not use the reserved
/// `noetaryn.` namespace.
fn check_user_role(role: &str) -> Result<(), ManifestError> {
    if !valid_role(role) || role.starts_with(RESERVED_PREFIX) {
        return invalid(format!("role {role:?} must match [a-z0-9][a-z0-9._/-]{{0,127}} outside the noetaryn. namespace"));
    }
    Ok(())
}

fn check_user_attributes(attributes: &BTreeMap<String, String>) -> Result<(), ManifestError> {
    if let Some(k) = attributes.keys().find(|k| k.starts_with(RESERVED_PREFIX)) {
        return invalid(format!("attribute key {k:?} is reserved"));
    }
    Ok(())
}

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

/// Streams an arbitrarily long ordered list of object references into a tree
/// of manifests with bounded memory (`max_entries` per level). Every segment is
/// handed to `sink` before any manifest that references it, which is exactly
/// the order in which they must be stored and cataloged.
#[derive(Debug)]
pub struct SegmentedBuilder {
    kind: ManifestKind,
    parents: Vec<Digest>,
    attributes: BTreeMap<String, String>,
    max_entries: usize,
    levels: Vec<Vec<ObjectRef>>,
    leaf_count: u64,
    leaf_bytes: u64,
}

impl SegmentedBuilder {
    pub fn new(
        kind: ManifestKind,
        mut parents: Vec<Digest>,
        attributes: BTreeMap<String, String>,
    ) -> Result<Self, ManifestError> {
        check_user_attributes(&attributes)?;
        parents.sort_unstable();
        parents.dedup();
        Ok(Self {
            kind,
            parents,
            attributes,
            max_entries: MAX_ENTRIES,
            levels: vec![Vec::new()],
            leaf_count: 0,
            leaf_bytes: 0,
        })
    }

    /// Lower fan-out, for tests that exercise deep trees cheaply.
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries.clamp(2, MAX_ENTRIES);
        self
    }

    pub fn leaf_count(&self) -> u64 {
        self.leaf_count
    }

    pub fn push<E, F>(&mut self, entry: ObjectRef, sink: &mut F) -> Result<(), E>
    where
        E: From<ManifestError>,
        F: FnMut(EncodedManifest) -> Result<(), E>,
    {
        check_user_role(&entry.role)?;
        self.leaf_bytes = self
            .leaf_bytes
            .checked_add(entry.bytes)
            .filter(|b| *b <= MAX_SAFE_INTEGER)
            .ok_or_else(|| ManifestError::Invalid("total leaf bytes overflow".into()))?;
        self.leaf_count += 1;
        self.levels[0].push(entry);
        if self.levels[0].len() > self.max_entries {
            self.spill(0, false, sink)?;
        }
        Ok(())
    }

    /// Emits a segment from level `level`: the first `max_entries` entries, or
    /// every pending entry when `all` is set.
    fn spill<E, F>(&mut self, level: usize, all: bool, sink: &mut F) -> Result<(), E>
    where
        E: From<ManifestError>,
        F: FnMut(EncodedManifest) -> Result<(), E>,
    {
        let take = if all { self.levels[level].len() } else { self.max_entries };
        let rest = self.levels[level].split_off(take);
        let entries = std::mem::replace(&mut self.levels[level], rest);
        let mut attributes = BTreeMap::new();
        attributes.insert(ATTR_SEGMENT_LEVEL.to_owned(), (level + 1).to_string());
        let segment = Manifest {
            format: MANIFEST_FORMAT.to_owned(),
            format_version: MANIFEST_FORMAT_VERSION,
            kind: self.kind,
            parent_digests: Vec::new(),
            object_references: entries,
            attributes,
        }
        .encode()?;
        let reference = segment.as_segment_ref();
        sink(segment)?;
        if self.levels.len() == level + 1 {
            self.levels.push(Vec::new());
        }
        self.levels[level + 1].push(reference);
        if self.levels[level + 1].len() > self.max_entries {
            self.spill(level + 1, false, sink)?;
        }
        Ok(())
    }

    /// Flushes partial segments and returns the root manifest (not passed to
    /// `sink`). A list that fits in one document yields a plain manifest.
    pub fn finish<E, F>(mut self, sink: &mut F) -> Result<EncodedManifest, E>
    where
        E: From<ManifestError>,
        F: FnMut(EncodedManifest) -> Result<(), E>,
    {
        if self.leaf_count == 0 {
            return Err(ManifestError::Invalid("a manifest needs at least one object".into()).into());
        }
        let mut level = 0;
        while level + 1 < self.levels.len() {
            if !self.levels[level].is_empty() {
                self.spill(level, true, sink)?;
            }
            level += 1;
        }
        let mut attributes = self.attributes;
        let segmented = self.levels.len() > 1;
        if segmented {
            attributes.insert(ATTR_LEAF_COUNT.to_owned(), self.leaf_count.to_string());
            attributes.insert(ATTR_LEAF_BYTES.to_owned(), self.leaf_bytes.to_string());
        }
        let root = Manifest {
            format: MANIFEST_FORMAT.to_owned(),
            format_version: MANIFEST_FORMAT_VERSION,
            kind: self.kind,
            parent_digests: self.parents,
            object_references: self.levels.pop().unwrap_or_default(),
            attributes,
        };
        Ok(root.encode()?)
    }
}

/// Visits every leaf reference of `root` in order, loading segments with
/// `load` (which must return the verified manifest for a digest). Checks that
/// segment levels, kinds and the recorded leaf count are consistent.
pub fn walk_leaves<E, L, V>(root: &Manifest, load: &mut L, visit: &mut V) -> Result<u64, E>
where
    E: From<ManifestError>,
    L: FnMut(&Digest) -> Result<Manifest, E>,
    V: FnMut(&ObjectRef) -> Result<(), E>,
{
    fn walk<E, L, V>(m: &Manifest, expect_level: Option<u32>, kind: ManifestKind, load: &mut L, visit: &mut V, n: &mut u64) -> Result<(), E>
    where
        E: From<ManifestError>,
        L: FnMut(&Digest) -> Result<Manifest, E>,
        V: FnMut(&ObjectRef) -> Result<(), E>,
    {
        if !m.is_segmented() {
            for r in &m.object_references {
                visit(r)?;
                *n += 1;
            }
            return Ok(());
        }
        let mut child_level = None;
        for r in &m.object_references {
            let child = load(&r.sha256)?;
            let level = child.segment_level().ok_or_else(|| ManifestError::Invalid("segment without level".into()))?;
            if child.kind != kind || expect_level.is_some_and(|l| l != level) || child_level.is_some_and(|l| l != level) {
                return Err(ManifestError::Invalid("inconsistent segment tree".into()).into());
            }
            child_level = Some(level);
            walk(&child, level.checked_sub(1).filter(|l| *l > 0), kind, load, visit, n)?;
        }
        Ok(())
    }
    let mut n = 0u64;
    let expect = root.segment_level().and_then(|l| l.checked_sub(1)).filter(|l| *l > 0);
    walk(root, expect, root.kind, load, visit, &mut n)?;
    if let Some(recorded) = root.attributes.get(ATTR_LEAF_COUNT) {
        if recorded.parse::<u64>().ok() != Some(n) {
            return Err(ManifestError::Invalid(format!("leaf count {n} does not match recorded {recorded}")).into());
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn leaf(i: u64) -> ObjectRef {
        ObjectRef { role: "shard".into(), sha256: Digest::of(&i.to_le_bytes()), bytes: i }
    }

    #[test]
    fn golden_encoding_and_identity() {
        let mut attrs = BTreeMap::new();
        attrs.insert("source".to_string(), "fixture".to_string());
        let m = Manifest::new(
            ManifestKind::Dataset,
            vec![],
            vec![ObjectRef { role: "train/shard-0".into(), sha256: Digest::of(b"abc"), bytes: 3 }],
            attrs,
        )
        .unwrap();
        let enc = m.encode().unwrap();
        let want = concat!(
            r#"{"attributes":{"source":"fixture"},"format":"noetaryn.manifest","format_version":1,"#,
            r#""kind":"dataset","object_references":[{"bytes":3,"role":"train/shard-0","#,
            r#""sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}],"parent_digests":[]}"#
        );
        assert_eq!(std::str::from_utf8(&enc.bytes).unwrap(), want);
        // Independently computed with Python hashlib over the same bytes.
        assert_eq!(enc.digest.to_hex(), "80cb4b484abd3069ec8beb50b11b5c60898799229269dd57d8628716e85090c4");
        assert_eq!(Manifest::decode_verified(&enc.bytes, &enc.digest).unwrap(), m);
    }

    #[test]
    fn rejects_invalid_manifests() {
        let one = vec![leaf(1)];
        assert!(Manifest::new(ManifestKind::Dataset, vec![], vec![], BTreeMap::new()).is_err());
        let bad_role = vec![ObjectRef { role: "../x".into(), ..leaf(1) }];
        assert!(Manifest::new(ManifestKind::Dataset, vec![], bad_role, BTreeMap::new()).is_err());
        let reserved = vec![ObjectRef { role: SEGMENT_ROLE.into(), ..leaf(1) }];
        assert!(Manifest::new(ManifestKind::Dataset, vec![], reserved, BTreeMap::new()).is_err());
        let mut attrs = BTreeMap::new();
        attrs.insert("noetaryn.leaf_count".into(), "1".into());
        assert!(Manifest::new(ManifestKind::Dataset, vec![], one.clone(), attrs).is_err());
        let mut m = Manifest::new(ManifestKind::Dataset, vec![], one, BTreeMap::new()).unwrap();
        m.parent_digests = vec![Digest::of(b"b"), Digest::of(b"a")];
        m.parent_digests.sort_unstable_by(|a, b| b.cmp(a));
        assert!(m.encode().is_err(), "unsorted parents must not encode");
        let bytes = br#"{"attributes":{},"extra":1,"format":"noetaryn.manifest","format_version":1,"kind":"dataset","object_references":[],"parent_digests":[]}"#;
        assert!(Manifest::decode(bytes).is_err(), "unknown fields must be rejected");
    }

    #[test]
    fn parents_are_canonicalized() {
        let (a, b) = (Digest::of(b"a"), Digest::of(b"b"));
        let m1 = Manifest::new(ManifestKind::Tokens, vec![b, a, b], vec![leaf(1)], BTreeMap::new()).unwrap();
        let m2 = Manifest::new(ManifestKind::Tokens, vec![a, b], vec![leaf(1)], BTreeMap::new()).unwrap();
        assert_eq!(m1.encode().unwrap().digest, m2.encode().unwrap().digest);
    }

    fn build(n: u64, fanout: usize) -> (EncodedManifest, HashMap<Digest, EncodedManifest>) {
        let mut store = HashMap::new();
        let mut sink = |seg: EncodedManifest| -> Result<(), ManifestError> {
            store.insert(seg.digest, seg);
            Ok(())
        };
        let mut b = SegmentedBuilder::new(ManifestKind::Dataset, vec![Digest::of(b"p")], BTreeMap::new())
            .unwrap()
            .with_max_entries(fanout);
        for i in 0..n {
            b.push(leaf(i), &mut sink).unwrap();
        }
        let root = b.finish(&mut sink).unwrap();
        (root, store)
    }

    #[test]
    fn segmented_tree_preserves_order_and_counts() {
        for (n, fanout, depth) in [(1u64, 4usize, 1usize), (4, 4, 1), (5, 4, 2), (16, 4, 2), (17, 4, 3), (1000, 7, 4)] {
            let (root, store) = build(n, fanout);
            assert_eq!(root.manifest.is_segmented(), depth > 1, "n={n}");
            assert!(root.manifest.object_references.len() <= fanout);
            assert_eq!(root.manifest.parent_digests, vec![Digest::of(b"p")]);
            let mut seen = Vec::new();
            let mut max_level = 0;
            let count = walk_leaves::<ManifestError, _, _>(
                &root.manifest,
                &mut |d| {
                    let seg = &store[d];
                    assert_eq!(Digest::of(&seg.bytes), *d);
                    let m = Manifest::decode_verified(&seg.bytes, d)?;
                    max_level = max_level.max(m.segment_level().unwrap());
                    Ok(m)
                },
                &mut |r| {
                    seen.push(r.bytes);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(count, n);
            assert_eq!(seen, (0..n).collect::<Vec<_>>(), "n={n}");
            // depth counts the root; the deepest loaded segment level is depth - 1.
            assert_eq!(max_level as usize, depth - 1, "n={n}");
            if depth > 1 {
                assert_eq!(root.manifest.attributes[ATTR_LEAF_COUNT], n.to_string());
            }
        }
    }

    #[test]
    fn walk_detects_tampered_leaf_count() {
        let (root, store) = build(9, 4);
        let mut m = root.manifest.clone();
        m.attributes.insert(ATTR_LEAF_COUNT.into(), "8".into());
        let res = walk_leaves::<ManifestError, _, _>(&m, &mut |d| Ok(store[d].manifest.clone()), &mut |_| Ok(()));
        assert!(res.is_err());
    }
}
