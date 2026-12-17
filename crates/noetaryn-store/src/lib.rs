// SPDX-License-Identifier: Apache-2.0
//! NOETARYN durable storage core (storage contract v1).
//!
//! * [`Digest`]: SHA-256 logical object identity (hardware accelerated where the
//!   CPU offers SHA extensions; detected at runtime by the RustCrypto `sha2` crate).
//! * [`canonical`]: RFC 8785 (JCS) canonical JSON for the manifest subset.
//! * [`manifest`]: versioned, hierarchical (segmented) manifests whose identity is
//!   the SHA-256 of their exact stored bytes.
//! * [`cas`]: the backend-neutral [`ObjectStore`] trait and [`LocalCas`], a POSIX
//!   implementation with streaming bounded-memory ingest, atomic no-replace
//!   publication, verification, quarantine and crash recovery.
//!
//! * [`safetensors`] and [`tokenshard`]: deterministic checkpoint-weight and
//!   token-shard formats (storage contract v1).
//!
//! The crate performs no network access and never deletes a published object.

pub mod canonical;
pub mod cas;
pub mod digest;
pub mod manifest;
pub mod parallel;
pub mod safetensors;
pub mod sys;
pub mod testdata;
pub mod tokenshard;

pub use cas::{
    CasError, CasOptions, FaultPoint, FsckReport, LocalCas, ObjectStore, PutOutcome, PutReceipt,
    RecoveryReport, ScanEntry, VerifyOutcome,
};
pub use digest::{Digest, DigestParseError, StreamHasher};
pub use manifest::{
    EncodedManifest, Manifest, ManifestError, ManifestKind, ObjectRef, SegmentedBuilder,
};
