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

mod codec;
mod segmented;
#[cfg(test)]
mod tests;
mod types;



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

pub use segmented::*;
pub use types::*;
