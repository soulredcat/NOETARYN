// SPDX-License-Identifier: Apache-2.0
//! Hierarchical (segmented) manifests: the bounded-memory builder and the
//! verified leaf walk.

use std::collections::BTreeMap;

use crate::identity::canonical::MAX_SAFE_INTEGER;
use crate::identity::digest::Digest;

use super::*;

/// Streams an arbitrarily long ordered list of object references into a tree
/// of manifests with bounded memory (`max_entries` per level). Every segment is
/// handed to `sink` before any manifest that references it, which is exactly
/// the order in which they must be stored and cataloged.
#[derive(Debug)]
pub struct SegmentedBuilder {
    pub(super) kind: ManifestKind,
    pub(super) parents: Vec<Digest>,
    pub(super) attributes: BTreeMap<String, String>,
    pub(super) max_entries: usize,
    pub(super) levels: Vec<Vec<ObjectRef>>,
    pub(super) leaf_count: u64,
    pub(super) leaf_bytes: u64,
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
    pub(super) fn spill<E, F>(&mut self, level: usize, all: bool, sink: &mut F) -> Result<(), E>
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
