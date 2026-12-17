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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    /// A new object was published.
    Stored,
    /// A verified identical object already existed.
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
    /// Streams `reader` to EOF into the store; returns once the object is durable.
    fn put(&self, reader: &mut dyn Read) -> Result<PutReceipt, CasError>;

    fn put_bytes(&self, bytes: &[u8]) -> Result<PutReceipt, CasError> {
        self.put(&mut &bytes[..])
    }

    /// Opens an object for streaming. The reader returns an `InvalidData` error
    /// at EOF if the bytes do not hash to `digest`; consumers must read to EOF.
    fn open(&self, digest: &Digest) -> Result<Box<dyn Read + Send>, CasError>;

    /// Reads a small object completely, verified, refusing anything above `limit` bytes.
    fn read_small(&self, digest: &Digest, limit: u64) -> Result<Vec<u8>, CasError>;

    /// Size of a stored object without reading it.
    fn size(&self, digest: &Digest) -> Result<Option<u64>, CasError>;

    /// Re-hashes the stored bytes; a corrupt object is quarantined.
    fn verify(&self, digest: &Digest) -> Result<VerifyOutcome, CasError>;

    /// Backend-specific location recorded in the catalog `representation` table.
    fn storage_key(&self, digest: &Digest) -> String;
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
    Object { digest: Digest, bytes: u64, modified: SystemTime },
    Stray(PathBuf),
}
