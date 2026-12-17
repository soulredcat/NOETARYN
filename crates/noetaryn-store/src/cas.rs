// SPDX-License-Identifier: Apache-2.0
//! Content-addressed object store.
//!
//! [`ObjectStore`] is the backend-neutral contract; [`LocalCas`] implements it
//! on a local POSIX filesystem with this layout under the store root:
//!
//! ```text
//! CAS_FORMAT                       format marker (checked on open)
//! LOCK                             flock: writers shared, maintenance exclusive
//! objects/sha256/<2>/<2>/<64 hex>  immutable published objects (mode 0444)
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

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::digest::{Digest, StreamHasher};
use crate::parallel;
use crate::sys::{self, Advice, LockMode};

pub const CAS_FORMAT_FILE: &str = "CAS_FORMAT";
const CAS_FORMAT: &str = "noetaryn-cas\nformat_version=1\nidentity=sha256\nencoding=raw\nlayout=objects/sha256/<first2>/<next2>/<64hex>\n";
const LOCK_FILE: &str = "LOCK";
const OBJECTS_DIR: &str = "objects/sha256";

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

trait IoContext<T> {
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

#[derive(Debug)]
pub struct LocalCas {
    root: PathBuf,
    objects: PathBuf,
    staging: PathBuf,
    quarantine: PathBuf,
    opts: CasOptions,
    _lock: File,
    durable_dirs: Mutex<HashSet<u16>>,
    seq: AtomicU64,
    #[cfg(feature = "fault-injection")]
    crash_at: Mutex<Option<FaultPoint>>,
}

/// Removes a staging file unless disarmed (published) or leaked (simulated crash).
struct StagingGuard(Option<PathBuf>);

impl StagingGuard {
    fn release(&mut self) {
        self.0 = None;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

fn now_nanos() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}

fn reject_symlink_root(root: &Path) -> Result<(), CasError> {
    match fs::symlink_metadata(root) {
        Ok(m) if m.file_type().is_symlink() || !m.is_dir() => Err(CasError::UnsafePath(root.to_path_buf())),
        Ok(_) => Ok(()),
        Err(e) => Err(e).ctx("stat", root),
    }
}

fn open_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW).open(path)
}

/// Reads until `buf` is full or EOF; returns the number of bytes read.
fn read_full(reader: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

impl LocalCas {
    /// Creates (if needed) and opens a store at `root`.
    pub fn init(root: impl AsRef<Path>, opts: CasOptions) -> Result<Self, CasError> {
        let root = root.as_ref();
        if !root.exists() {
            fs::create_dir_all(root).ctx("create", root)?;
        }
        reject_symlink_root(root)?;
        let marker = root.join(CAS_FORMAT_FILE);
        let existing = match fs::read_to_string(&marker) {
            Ok(text) if text == CAS_FORMAT => true,
            Ok(_) => return Err(CasError::NotACasRoot(root.to_path_buf())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(e).ctx("read", &marker),
        };
        if !existing {
            // Never adopt a directory that holds anything but an interrupted init.
            for entry in fs::read_dir(root).ctx("list", root)? {
                let name = entry.ctx("list", root)?.file_name();
                if !["objects", "staging", "quarantine", LOCK_FILE].iter().any(|k| name == *k) {
                    return Err(CasError::NotACasRoot(root.to_path_buf()));
                }
            }
        }
        for sub in [OBJECTS_DIR, "staging", "quarantine"] {
            let p = root.join(sub);
            fs::create_dir_all(&p).ctx("create", &p)?;
        }
        match existing {
            true => {}
            false => {
                let tmp = root.join("staging").join(format!("cas-format-{}.tmp", std::process::id()));
                {
                    let mut f = File::create(&tmp).ctx("create", &tmp)?;
                    f.write_all(CAS_FORMAT.as_bytes()).ctx("write", &tmp)?;
                    f.sync_all().ctx("fsync", &tmp)?;
                }
                match sys::rename_noreplace(&tmp, &marker) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                        let _ = fs::remove_file(&tmp);
                    }
                    Err(e) => return Err(e).ctx("publish", &marker),
                }
            }
        }
        for dir in [root.join("objects"), root.to_path_buf()] {
            sys::fsync_dir(&dir).ctx("fsync", &dir)?;
        }
        Self::open(root, opts)
    }

    /// Opens an existing store for reading and writing (shared lock).
    pub fn open(root: impl AsRef<Path>, opts: CasOptions) -> Result<Self, CasError> {
        Self::open_with_lock(root.as_ref(), opts, LockMode::Shared)
    }

    fn open_with_lock(root: &Path, opts: CasOptions, mode: LockMode) -> Result<Self, CasError> {
        reject_symlink_root(root)?;
        let marker = root.join(CAS_FORMAT_FILE);
        match fs::read_to_string(&marker) {
            Ok(text) if text == CAS_FORMAT => {}
            _ => return Err(CasError::NotACasRoot(root.to_path_buf())),
        }
        let lock_path = root.join(LOCK_FILE);
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&lock_path)
            .ctx("open", &lock_path)?;
        if !sys::try_flock(&lock, mode).ctx("flock", &lock_path)? {
            return Err(CasError::Busy(root.to_path_buf()));
        }
        let opts = CasOptions {
            buffer_bytes: opts.buffer_bytes.clamp(64 << 10, 256 << 20),
            pipeline_depth: opts.pipeline_depth.clamp(2, 64),
            ..opts
        };
        Ok(Self {
            root: root.to_path_buf(),
            objects: root.join(OBJECTS_DIR),
            staging: root.join("staging"),
            quarantine: root.join("quarantine"),
            opts,
            _lock: lock,
            durable_dirs: Mutex::new(HashSet::new()),
            seq: AtomicU64::new(0),
            #[cfg(feature = "fault-injection")]
            crash_at: Mutex::new(None),
        })
    }

    /// Crash recovery. Requires that no other handle has the store open, then
    /// removes staging leftovers: by construction they were never published,
    /// so no catalog record can reference them.
    pub fn recover(root: impl AsRef<Path>) -> Result<RecoveryReport, CasError> {
        let cas = Self::open_with_lock(root.as_ref(), CasOptions::default(), LockMode::Exclusive)?;
        let mut report = RecoveryReport::default();
        for entry in fs::read_dir(&cas.staging).ctx("list", &cas.staging)? {
            let entry = entry.ctx("list", &cas.staging)?;
            let meta = entry.metadata().ctx("stat", &entry.path())?;
            fs::remove_file(entry.path()).ctx("remove", &entry.path())?;
            report.staging_files_removed += 1;
            report.staging_bytes_removed += meta.len();
        }
        sys::fsync_dir(&cas.staging).ctx("fsync", &cas.staging)?;
        Ok(report)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn options(&self) -> &CasOptions {
        &self.opts
    }

    #[cfg(feature = "fault-injection")]
    pub fn set_crash_point(&self, point: Option<FaultPoint>) {
        *self.crash_at.lock().unwrap_or_else(|e| e.into_inner()) = point;
    }

    #[inline]
    fn fault(&self, point: FaultPoint, guard: &mut StagingGuard) -> Result<(), CasError> {
        #[cfg(feature = "fault-injection")]
        if *self.crash_at.lock().unwrap_or_else(|e| e.into_inner()) == Some(point) {
            guard.release(); // a crashed process leaves its staging file behind
            return Err(CasError::InjectedCrash(point));
        }
        let _ = (point, guard);
        Ok(())
    }

    pub fn object_path(&self, d: &Digest) -> PathBuf {
        let hex = d.to_hex();
        self.objects.join(&hex[0..2]).join(&hex[2..4]).join(hex)
    }

    /// Ensures both fan-out directories of `d` exist and their entries are
    /// durable. The parent is synced the first time this process touches a
    /// directory, even if another thread or process created it, which closes
    /// the window where an object lands in a not-yet-durable directory.
    fn ensure_object_dir(&self, d: &Digest) -> Result<PathBuf, CasError> {
        let b = d.as_bytes();
        let key = u16::from_be_bytes([b[0], b[1]]);
        let hex = d.to_hex();
        let l1 = self.objects.join(&hex[0..2]);
        let l2 = l1.join(&hex[2..4]);
        if self.durable_dirs.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            return Ok(l2);
        }
        for (dir, parent) in [(&l1, &self.objects), (&l2, &l1)] {
            match fs::create_dir(dir) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => reject_symlink_root(dir)?,
                Err(e) => return Err(e).ctx("create", dir),
            }
            sys::fsync_dir(parent).ctx("fsync", parent)?;
        }
        self.durable_dirs.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
        Ok(l2)
    }

    fn create_staging(&self) -> Result<(PathBuf, File), CasError> {
        let name = format!(
            "put-{}-{}-{}.tmp",
            std::process::id(),
            self.seq.fetch_add(1, Ordering::Relaxed),
            now_nanos()
        );
        let path = self.staging.join(name);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
            .ctx("create", &path)?;
        Ok((path, file))
    }

    /// Hashes on the calling thread while a second thread writes, so CPU (SHA)
    /// and storage work overlap. Memory is bounded by
    /// `(pipeline_depth + 1) * buffer_bytes` per concurrent put.
    fn stream_into(&self, reader: &mut dyn Read, file: &mut File, path: &Path) -> Result<(Digest, u64), CasError> {
        let size = self.opts.buffer_bytes;
        let mut first = vec![0u8; size];
        let n = read_full(reader, &mut first).ctx("read", Path::new("<input>"))?;
        let mut hasher = StreamHasher::new();
        if n < size {
            hasher.update(&first[..n]);
            file.write_all(&first[..n]).ctx("write", path)?;
            return Ok(hasher.finish());
        }
        let depth = self.opts.pipeline_depth;
        let (to_writer, from_hasher) = mpsc::sync_channel::<(Vec<u8>, usize)>(depth);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(depth + 1);
        let (read_result, write_result) = std::thread::scope(|scope| {
            let writer = scope.spawn(move || -> io::Result<()> {
                for (buf, len) in from_hasher {
                    file.write_all(&buf[..len])?;
                    let _ = recycle_tx.send(buf);
                }
                Ok(())
            });
            let mut allocated = 1usize;
            let (mut buf, mut len) = (first, n);
            let read_result = loop {
                hasher.update(&buf[..len]);
                if to_writer.send((buf, len)).is_err() {
                    break Ok(()); // writer failed; its error is reported below
                }
                let mut next = match recycle_rx.try_recv() {
                    Ok(b) => b,
                    Err(_) if allocated <= depth => {
                        allocated += 1;
                        vec![0u8; size]
                    }
                    Err(_) => match recycle_rx.recv() {
                        Ok(b) => b,
                        Err(_) => break Ok(()),
                    },
                };
                match read_full(reader, &mut next) {
                    Ok(0) => break Ok(()),
                    Ok(m) => {
                        buf = next;
                        len = m;
                    }
                    Err(e) => break Err(e),
                }
            };
            drop(to_writer);
            let write_result = writer.join().unwrap_or_else(|_| Err(io::Error::other("writer thread panicked")));
            (read_result, write_result)
        });
        read_result.ctx("read", Path::new("<input>"))?;
        write_result.ctx("write", path)?;
        Ok(hasher.finish())
    }

    fn quarantine_object(&self, path: &Path, d: &Digest) -> Result<Option<PathBuf>, CasError> {
        let dest = self.quarantine.join(format!(
            "{}.{}.{}.corrupt",
            d.to_hex(),
            now_nanos(),
            self.seq.fetch_add(1, Ordering::Relaxed)
        ));
        match sys::rename_noreplace(path, &dest) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).ctx("quarantine", path),
        }
        if let Some(parent) = path.parent() {
            sys::fsync_dir(parent).ctx("fsync", parent)?;
        }
        sys::fsync_dir(&self.quarantine).ctx("fsync", &self.quarantine)?;
        Ok(Some(dest))
    }

    /// Ingests a local file. Symlinks and non-regular files are refused.
    pub fn put_file(&self, path: &Path) -> Result<PutReceipt, CasError> {
        let file = match open_nofollow(path) {
            Ok(f) => f,
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path.to_path_buf())),
            Err(e) => return Err(e).ctx("open", path),
        };
        if !file.metadata().ctx("stat", path)?.is_file() {
            return Err(CasError::UnsafePath(path.to_path_buf()));
        }
        sys::fadvise(&file, Advice::Sequential);
        let receipt = self.put(&mut &file)?;
        if self.opts.drop_cache {
            sys::fadvise(&file, Advice::DontNeed);
        }
        Ok(receipt)
    }

    /// Walks the object tree in directory order with O(1) memory per entry.
    pub fn scan(&self, mut visit: impl FnMut(ScanEntry) -> Result<(), CasError>) -> Result<(), CasError> {
        let is_hex2 = |n: &str| n.len() == 2 && n.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
        let mut l1s: Vec<_> = fs::read_dir(&self.objects).ctx("list", &self.objects)?.collect::<Result<_, _>>().ctx("list", &self.objects)?;
        l1s.sort_by_key(|e| e.file_name());
        for l1 in l1s {
            let (p1, n1) = (l1.path(), l1.file_name().to_string_lossy().into_owned());
            if !is_hex2(&n1) || !l1.file_type().ctx("stat", &p1)?.is_dir() {
                visit(ScanEntry::Stray(p1))?;
                continue;
            }
            let mut l2s: Vec<_> = fs::read_dir(&p1).ctx("list", &p1)?.collect::<Result<_, _>>().ctx("list", &p1)?;
            l2s.sort_by_key(|e| e.file_name());
            for l2 in l2s {
                let (p2, n2) = (l2.path(), l2.file_name().to_string_lossy().into_owned());
                if !is_hex2(&n2) || !l2.file_type().ctx("stat", &p2)?.is_dir() {
                    visit(ScanEntry::Stray(p2))?;
                    continue;
                }
                for obj in fs::read_dir(&p2).ctx("list", &p2)? {
                    let obj = obj.ctx("list", &p2)?;
                    let path = obj.path();
                    let name = obj.file_name().to_string_lossy().into_owned();
                    let meta = obj.metadata().ctx("stat", &path)?;
                    match Digest::parse_hex(&name) {
                        Ok(d) if meta.file_type().is_file() && name[0..2] == n1 && name[2..4] == n2 => {
                            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                            visit(ScanEntry::Object { digest: d, bytes: meta.len(), modified })?;
                        }
                        _ => visit(ScanEntry::Stray(path))?,
                    }
                }
            }
        }
        Ok(())
    }

    /// Verifies every object with `jobs` parallel workers. Corrupt objects are
    /// quarantined; strays are reported, never deleted.
    pub fn fsck(&self, jobs: usize) -> Result<FsckReport, CasError> {
        fn lock(r: &Mutex<FsckReport>) -> std::sync::MutexGuard<'_, FsckReport> {
            r.lock().unwrap_or_else(|e| e.into_inner())
        }
        let report = Mutex::new(FsckReport::default());
        parallel::run_pool(
            jobs,
            |emit| {
                self.scan(|entry| {
                    match entry {
                        ScanEntry::Object { digest, .. } => {
                            emit(digest);
                        }
                        ScanEntry::Stray(p) => lock(&report).strays.push(p),
                    }
                    Ok(())
                })
            },
            |digest| {
                let outcome = self.verify(&digest)?;
                let mut r = lock(&report);
                match outcome {
                    VerifyOutcome::Valid { bytes } => {
                        r.objects_verified += 1;
                        r.bytes_verified += bytes;
                    }
                    VerifyOutcome::Missing => r.vanished += 1,
                    VerifyOutcome::Corrupt { quarantined_as } => r.corrupt.push((digest, quarantined_as)),
                }
                Ok(())
            },
        )?;
        let mut report = report.into_inner().unwrap_or_else(|e| e.into_inner());
        report.staging_files = fs::read_dir(&self.staging).ctx("list", &self.staging)?.count() as u64;
        report.corrupt.sort();
        report.strays.sort();
        Ok(report)
    }
}

impl ObjectStore for LocalCas {
    fn put(&self, reader: &mut dyn Read) -> Result<PutReceipt, CasError> {
        let (staging_path, mut file) = self.create_staging()?;
        let mut guard = StagingGuard(Some(staging_path.clone()));
        let (digest, bytes) = self.stream_into(reader, &mut file, &staging_path)?;
        self.fault(FaultPoint::AfterStagingWrite, &mut guard)?;
        file.sync_data().ctx("fdatasync", &staging_path)?;
        file.set_permissions(Permissions::from_mode(0o444)).ctx("chmod", &staging_path)?;
        self.fault(FaultPoint::AfterStagingSync, &mut guard)?;
        if self.opts.drop_cache {
            sys::fadvise(&file, Advice::DontNeed);
        }
        drop(file);
        let dir = self.ensure_object_dir(&digest)?;
        let target = dir.join(digest.to_hex());
        let mut repaired = false;
        for _ in 0..4 {
            match sys::rename_noreplace(&staging_path, &target) {
                Ok(()) => {
                    guard.release();
                    self.fault(FaultPoint::AfterPublish, &mut guard)?;
                    sys::fsync_dir(&dir).ctx("fsync", &dir)?;
                    let outcome = if repaired { PutOutcome::Repaired } else { PutOutcome::Stored };
                    return Ok(PutReceipt { digest, bytes, outcome });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => match self.verify(&digest)? {
                    VerifyOutcome::Valid { .. } => {
                        return Ok(PutReceipt { digest, bytes, outcome: PutOutcome::Deduplicated });
                    }
                    VerifyOutcome::Corrupt { .. } => repaired = true,
                    VerifyOutcome::Missing => {}
                },
                Err(e) => return Err(e).ctx("publish", &target),
            }
        }
        Err(CasError::PublishContention(digest))
    }

    fn open(&self, digest: &Digest) -> Result<Box<dyn Read + Send>, CasError> {
        let path = self.object_path(digest);
        let file = match open_nofollow(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(CasError::NotFound(*digest)),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path)),
            Err(e) => return Err(e).ctx("open", &path),
        };
        sys::fadvise(&file, Advice::Sequential);
        Ok(Box::new(VerifyingReader { file, hasher: Some(StreamHasher::new()), expected: *digest }))
    }

    fn read_small(&self, digest: &Digest, limit: u64) -> Result<Vec<u8>, CasError> {
        let actual = self.size(digest)?.ok_or(CasError::NotFound(*digest))?;
        if actual > limit {
            return Err(CasError::TooLarge { digest: *digest, actual, limit });
        }
        let mut out = Vec::with_capacity(actual as usize);
        let path = self.object_path(digest);
        match self.open(digest)?.take(limit + 1).read_to_end(&mut out) {
            Ok(_) if out.len() as u64 <= limit => Ok(out),
            Ok(_) => Err(CasError::TooLarge { digest: *digest, actual: out.len() as u64, limit }),
            Err(e) if e.kind() == io::ErrorKind::InvalidData => match self.verify(digest)? {
                VerifyOutcome::Corrupt { quarantined_as } => Err(CasError::Corrupt { digest: *digest, quarantined_as }),
                VerifyOutcome::Missing => Err(CasError::NotFound(*digest)),
                VerifyOutcome::Valid { .. } => Err(e).ctx("read", &path),
            },
            Err(e) => Err(e).ctx("read", &path),
        }
    }

    fn size(&self, digest: &Digest) -> Result<Option<u64>, CasError> {
        let path = self.object_path(digest);
        match fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_file() => Ok(Some(m.len())),
            Ok(_) => Err(CasError::UnsafePath(path)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).ctx("stat", &path),
        }
    }

    fn verify(&self, digest: &Digest) -> Result<VerifyOutcome, CasError> {
        let path = self.object_path(digest);
        let file = match open_nofollow(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(VerifyOutcome::Missing),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                // A planted symlink is never trusted as an object.
                return Ok(match self.quarantine_object(&path, digest)? {
                    Some(q) => VerifyOutcome::Corrupt { quarantined_as: q },
                    None => VerifyOutcome::Missing,
                });
            }
            Err(e) => return Err(e).ctx("open", &path),
        };
        let regular = file.metadata().ctx("stat", &path)?.is_file();
        let hashed = if regular {
            sys::fadvise(&file, Advice::Sequential);
            let r = Digest::of_reader(&mut &file, self.opts.buffer_bytes).ctx("read", &path)?;
            if self.opts.drop_cache {
                sys::fadvise(&file, Advice::DontNeed);
            }
            Some(r)
        } else {
            None
        };
        match hashed {
            Some((actual, bytes)) if actual == *digest => Ok(VerifyOutcome::Valid { bytes }),
            _ => Ok(match self.quarantine_object(&path, digest)? {
                Some(q) => VerifyOutcome::Corrupt { quarantined_as: q },
                None => VerifyOutcome::Missing,
            }),
        }
    }

    fn storage_key(&self, digest: &Digest) -> String {
        let hex = digest.to_hex();
        format!("{OBJECTS_DIR}/{}/{}/{hex}", &hex[0..2], &hex[2..4])
    }
}

/// Streams an object and fails at EOF if its bytes do not match the digest.
struct VerifyingReader {
    file: File,
    hasher: Option<StreamHasher>,
    expected: Digest,
}

impl Read for VerifyingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        if n > 0 {
            if let Some(h) = self.hasher.as_mut() {
                h.update(&buf[..n]);
            }
        } else if !buf.is_empty() {
            if let Some(h) = self.hasher.take() {
                let (actual, _) = h.finish();
                if actual != self.expected {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("object {} failed verification (got {actual})", self.expected),
                    ));
                }
            }
        }
        Ok(n)
    }
}
