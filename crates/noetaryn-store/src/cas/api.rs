// SPDX-License-Identifier: Apache-2.0
//! Errors, outcomes, options and reports, and the backend-neutral
//! [`ObjectStore`] trait.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::identity::digest::Digest;

use super::*;

#[derive(Debug, thiserror::Error)]
pub enum CasError {
    #[error("{op} {path}: {source}")]
    Io {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("not a NOETARYN CAS root (missing or different {CAS_FORMAT_FILE}): {0}")]
    NotACasRoot(PathBuf),
    #[error("refusing symlink or non-regular file: {0}")]
    UnsafePath(PathBuf),
    #[error("object {0} not found")]
    NotFound(Digest),
    #[error("object {0} was erased by a legal deletion; it cannot be read or stored again")]
    Erased(Digest),
    #[error("object {0} is stored compressed and cannot be mapped")]
    NotMappable(Digest),
    #[error("object {digest} failed verification; quarantined as {quarantined_as}")]
    Corrupt { digest: Digest, quarantined_as: PathBuf },
    #[error("object {digest} is {actual} bytes, limit {limit}")]
    TooLarge { digest: Digest, actual: u64, limit: u64 },
    #[error("CAS {0} is in use; maintenance needs exclusive access")]
    Busy(PathBuf),
    #[error("could not publish object {0} after repeated races")]
    PublishContention(Digest),
    #[error("injected crash at {0:?}")]
    InjectedCrash(FaultPoint),
}

pub(super) trait IoContext<T> {
    fn ctx(self, op: &'static str, path: &Path) -> Result<T, CasError>;
}

impl<T> IoContext<T> for io::Result<T> {
    fn ctx(self, op: &'static str, path: &Path) -> Result<T, CasError> {
        self.map_err(|source| CasError::Io { op, path: path.to_path_buf(), source })
    }
}

/// How a stored copy of an object is encoded (storage contract v1). The
/// identity is always the SHA-256 of the logical bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Encoding {
    /// The logical bytes themselves. Only raw copies can be mapped.
    Raw,
    /// Independent Zstandard frames of at most 4 MiB each, compressed in
    /// parallel, followed by a seek table (the Zstandard seekable format).
    /// Any Zstandard decoder reads it; the seek table gives the logical size.
    Zstd,
}

impl Encoding {
    /// The name the catalog's `representation` table records.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Zstd => "zstd",
        }
    }
}

/// One stored copy of an object, as the catalog's `representation` table
/// records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Representation {
    pub encoding: Encoding,
    /// SHA-256 of the stored bytes (the logical digest for raw copies).
    pub physical_sha256: Digest,
    pub physical_bytes: u64,
    /// Backend-specific location.
    pub storage_key: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    /// A new object was published.
    Stored,
    /// A verified identical object already existed (for a compressed put,
    /// also a raw copy).
    Deduplicated,
    /// An existing copy failed verification, was quarantined and replaced.
    Repaired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PutReceipt {
    pub digest: Digest,
    pub bytes: u64,
    pub outcome: PutOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyOutcome {
    Valid { bytes: u64 },
    Missing,
    Corrupt { quarantined_as: PathBuf },
}

/// Crash points for deterministic recovery tests (`fault-injection` feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultPoint {
    /// Bytes written to staging but not yet synced.
    AfterStagingWrite,
    /// Staging file durable but not yet published.
    AfterStagingSync,
    /// Renamed into place but the directory entry not yet synced.
    AfterPublish,
}

/// Backend-neutral object store contract. Identities are SHA-256 digests of
/// logical bytes, so moving data between backends is copy-and-verify.
pub trait ObjectStore: Send + Sync + std::fmt::Debug {
    /// Streams `reader` to EOF into the store as a raw copy; returns once the
    /// object is durable.
    fn put(&self, reader: &mut dyn Read) -> Result<PutReceipt, CasError> {
        self.put_encoded(reader, Encoding::Raw)
    }

    /// Streams `reader` to EOF into the store with `encoding`; returns once
    /// the object is durable.
    fn put_encoded(&self, reader: &mut dyn Read, encoding: Encoding) -> Result<PutReceipt, CasError>;

    fn put_bytes(&self, bytes: &[u8]) -> Result<PutReceipt, CasError> {
        self.put(&mut &bytes[..])
    }

    /// Opens an object's logical bytes for streaming, from a raw copy when
    /// there is one. The reader returns an `InvalidData` error at EOF if the
    /// bytes do not hash to `digest`; consumers must read to EOF.
    fn open(&self, digest: &Digest) -> Result<Box<dyn Read + Send>, CasError>;

    /// Reads a small object completely, verified, refusing anything above `limit` bytes.
    fn read_small(&self, digest: &Digest, limit: u64) -> Result<Vec<u8>, CasError>;

    /// Logical size of a stored object without reading its bytes.
    fn size(&self, digest: &Digest) -> Result<Option<u64>, CasError>;

    /// Re-hashes the logical bytes of every stored copy; corrupt copies are
    /// quarantined. Valid if a valid copy remains.
    fn verify(&self, digest: &Digest) -> Result<VerifyOutcome, CasError>;

    /// The encoding of the copy that reads use, if the object is stored.
    fn encoding(&self, digest: &Digest) -> Result<Option<Encoding>, CasError>;

    /// All stored copies, with their physical identity and location.
    fn representations(&self, digest: &Digest) -> Result<Vec<Representation>, CasError>;

    /// Opens the exact stored bytes of one representation for transfer.
    fn open_physical(&self, digest: &Digest, encoding: Encoding) -> Result<Box<dyn Read + Send>, CasError>;

    /// Imports an exact physical copy after checking both identities and sizes.
    fn put_physical(&self, reader: &mut dyn Read, digest: &Digest, bytes: u64, rep: &Representation) -> Result<(), CasError>;

    /// Legal erasure: durably removes every copy of `digest`, including
    /// quarantined ones, and refuses it from then on, for reads and for new
    /// copies ([`CasError::Erased`]). Returns the files removed; repeating a
    /// call finishes an interrupted erasure.
    fn erase(&self, digest: &Digest) -> Result<u64, CasError>;
}

#[derive(Debug, Clone)]
pub struct CasOptions {
    /// Size of each I/O buffer.
    pub buffer_bytes: usize,
    /// Buffers in flight between the hashing and writing stages of one put.
    pub pipeline_depth: usize,
    /// Evict written/verified pages from the page cache (bulk ingest and
    /// scrubbing should not push hot data out of RAM).
    pub drop_cache: bool,
}

impl Default for CasOptions {
    fn default() -> Self {
        Self { buffer_bytes: 4 << 20, pipeline_depth: 3, drop_cache: false }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FsckReport {
    /// Stored copies verified, and their logical bytes.
    pub objects_verified: u64,
    pub bytes_verified: u64,
    pub corrupt: Vec<(Digest, PathBuf)>,
    /// Objects that disappeared between listing and verification.
    pub vanished: u64,
    /// Entries in the object tree that are not well-formed object files.
    pub strays: Vec<PathBuf>,
    pub staging_files: u64,
}

impl FsckReport {
    pub fn is_clean(&self) -> bool {
        self.corrupt.is_empty() && self.strays.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    pub staging_files_removed: u64,
    pub staging_bytes_removed: u64,
}

/// One entry produced by [`LocalCas::scan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanEntry {
    /// One stored copy; `bytes` is its size on disk.
    Object { digest: Digest, encoding: Encoding, bytes: u64, modified: SystemTime },
    Stray(PathBuf),
}
