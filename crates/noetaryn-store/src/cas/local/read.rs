// SPDX-License-Identifier: Apache-2.0
//! [`ObjectStore`] for [`LocalCas`]: publication, verified reads, verified
//! read-only mappings and the verifying reader.

use std::fs::{self, File, Permissions};
use std::io::{self, Read};
use std::ops::Deref;
use std::os::unix::fs::PermissionsExt;

use memmap2::{Advice as MapAdvice, Mmap};

use crate::identity::digest::{Digest, StreamHasher};
use crate::platform::sys::{self, Advice};

use super::*;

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

/// A published object mapped read-only after its SHA-256 was checked.
/// Published objects are immutable (storage contract v1: written once,
/// mode 0444, never replaced in place), so the mapping keeps the verified
/// bytes; the kernel's page cache holds them, not the process heap.
#[derive(Debug)]
pub struct MappedObject(Mmap);

impl Deref for MappedObject {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl LocalCas {
    /// Maps object `digest` and verifies it, for random reads of large
    /// objects. A corrupt object is quarantined, as by [`ObjectStore::verify`].
    pub fn map_verified(&self, digest: &Digest) -> Result<MappedObject, CasError> {
        let path = self.object_path(digest);
        let file = match open_nofollow(&path) {
            Ok(f) if f.metadata().ctx("stat", &path)?.is_file() => f,
            Ok(_) => return Err(CasError::UnsafePath(path)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(CasError::NotFound(*digest)),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path)),
            Err(e) => return Err(e).ctx("open", &path),
        };
        // SAFETY: the file is a published object, which nothing writes,
        // truncates or replaces in place while it is published; quarantine
        // renames it, which leaves mapped pages intact.
        let map = unsafe { Mmap::map(&file) }.ctx("mmap", &path)?;
        map.advise(MapAdvice::Sequential).ctx("madvise", &path)?;
        if Digest::of(&map) == *digest {
            map.advise(MapAdvice::Random).ctx("madvise", &path)?;
            return Ok(MappedObject(map));
        }
        drop(map);
        match self.verify(digest)? {
            VerifyOutcome::Corrupt { quarantined_as } => Err(CasError::Corrupt { digest: *digest, quarantined_as }),
            VerifyOutcome::Missing => Err(CasError::NotFound(*digest)),
            VerifyOutcome::Valid { .. } => Err(io::Error::new(io::ErrorKind::InvalidData, "object changed while mapped")).ctx("mmap", &path),
        }
    }
}

/// Streams an object and fails at EOF if its bytes do not match the digest.
pub(super) struct VerifyingReader {
    pub(super) file: File,
    pub(super) hasher: Option<StreamHasher>,
    pub(super) expected: Digest,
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
