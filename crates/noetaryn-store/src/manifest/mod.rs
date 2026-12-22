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
mod format;
mod segmented;
#[cfg(test)]
mod tests;
mod types;

pub use format::*;
pub use segmented::*;
pub use types::*;
