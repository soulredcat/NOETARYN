// SPDX-License-Identifier: Apache-2.0
//! Content-addressed object store.
//!
//! [`ObjectStore`] is the backend-neutral contract; [`LocalCas`] implements it
//! on a local POSIX filesystem with this layout under the store root:
//!
//! ```text
//! CAS_FORMAT                       format marker (checked on open)
//! LOCK                             flock: writers shared, maintenance exclusive
//! objects/sha256/<2>/<2>/<64 hex>  raw copies of published objects (mode 0444)
//! objects/sha256-zstd/<2>/<2>/<64 hex>
//!                                  Zstandard copies (seekable format, mode 0444)
//! objects/erased-sha256/<2>/<2>/<64 hex>
//!                                  empty markers of legally erased objects
//! staging/                         in-flight writes, never referenced
//! quarantine/                      objects that failed verification
//! ```
//!
//! Publication protocol (storage contract v1): stream into a staging file while
//! hashing, `fdatasync`, atomically publish with `renameat2(RENAME_NOREPLACE)`,
//! then `fsync` the directory. A reader can therefore never observe a partial
//! object and an existing object is never replaced. An existing object is
//! re-verified before a write is reported as deduplicated; a corrupt one is
//! quarantined and replaced by the fresh copy.
//!
//! An object is identified by the SHA-256 of its logical bytes whatever its
//! encoding. Reads use a raw copy when there is one; only raw copies can be
//! mapped.
//!
//! Legal erasure ([`ObjectStore::erase`]) writes the object's marker first,
//! then removes every copy; from then on the object can neither be read nor
//! stored again ([`CasError::Erased`]).

mod api;
mod local;

pub use api::*;
pub use local::{LocalCas, MappedObject, CAS_FORMAT_FILE, FRAME_BYTES};
