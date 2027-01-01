// SPDX-License-Identifier: Apache-2.0
//! NOETARYN durable storage core (storage contract v1).
//!
//! * [`Digest`]: SHA-256 logical object identity (hardware accelerated where the
//!   CPU offers SHA extensions; detected at runtime by the RustCrypto `sha2` crate).
//! * [`identity`]: SHA-256 digests and RFC 8785 (JCS) canonical JSON for the manifest subset.
//! * [`manifest`]: versioned, hierarchical (segmented) manifests whose identity is
//!   the SHA-256 of their exact stored bytes.
//! * [`cas`]: the backend-neutral [`ObjectStore`] trait and [`LocalCas`], a POSIX
//!   implementation with streaming bounded-memory ingest, atomic no-replace
//!   publication, verification, quarantine and crash recovery.
//!
//! * [`formats`]: deterministic checkpoint-weight and token-shard formats and
//!   the knowledge tree that places every token shard (storage contract v1).
//!
//! * [`platform`]: operating-system primitives and thread-parallel helpers.
//!
//! The crate performs no network access and never deletes a published object.

pub mod cas;
pub mod formats;
pub mod identity;
pub mod manifest;
pub mod platform;
pub mod testdata;

pub use cas::{
    CasError, CasOptions, Encoding, FaultPoint, FsckReport, LocalCas, MappedObject, ObjectStore,
    PutOutcome, PutReceipt, RecoveryReport, Representation, ScanEntry, VerifyOutcome, FRAME_BYTES,
};
pub use identity::digest::{Digest, DigestParseError, StreamHasher};
pub use manifest::{
    EncodedManifest, Manifest, ManifestError, ManifestKind, ObjectRef, SegmentedBuilder,
};
