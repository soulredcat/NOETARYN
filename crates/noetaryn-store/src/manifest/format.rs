// SPDX-License-Identifier: Apache-2.0
//! Constants of manifest format v1: the format name and version, document
//! limits, and the reserved `noetaryn.` roles and attributes.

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
pub(super) const RESERVED_PREFIX: &str = "noetaryn.";
