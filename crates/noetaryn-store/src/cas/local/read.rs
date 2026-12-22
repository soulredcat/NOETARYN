// SPDX-License-Identifier: Apache-2.0
//! [`ObjectStore`] for [`LocalCas`]: verified reads of every encoding,
//! verification of each copy, verified read-only mappings of raw copies and
//! the verifying reader.

use std::fs;
use std::io::{self, Read};
use std::ops::Deref;

use memmap2::{Advice as MapAdvice, Mmap};

use crate::identity::digest::{Digest, StreamHasher};
use crate::platform::sys::{self, Advice};

use super::seekable::{self, Decoded};
use super::*;

impl ObjectStore for LocalCas {
    fn put_encoded(&self, reader: &mut dyn Read, encoding: Encoding) -> Result<PutReceipt, CasError> {
        self.put_copy(reader, encoding)
    }

    fn open(&self, digest: &Digest) -> Result<Box<dyn Read + Send>, CasError> {
        self.refuse_erased(digest)?;
        for encoding in COPIES {
            let path = self.copy_path(digest, encoding);
            let file = match open_nofollow(&path) {
                Ok(f) if f.metadata().ctx("stat", &path)?.is_file() => f,
                Ok(_) => return Err(CasError::UnsafePath(path)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path)),
                Err(e) => return Err(e).ctx("open", &path),
            };
            sys::fadvise(&file, Advice::Sequential);
            let inner: Box<dyn Read + Send> = match encoding {
                Encoding::Raw => Box::new(file),
                Encoding::Zstd => Box::new(Decoded::open(file).ctx("open", &path)?),
            };
            return Ok(Box::new(VerifyingReader { inner, hasher: Some(StreamHasher::new()), expected: *digest }));
        }
        Err(CasError::NotFound(*digest))
    }

    fn read_small(&self, digest: &Digest, limit: u64) -> Result<Vec<u8>, CasError> {
        let actual = self.size(digest)?.ok_or(CasError::NotFound(*digest))?;
        if actual > limit {
            return Err(CasError::TooLarge { digest: *digest, actual, limit });
        }
        let mut out = Vec::with_capacity(actual as usize);
        let path = self.object_path(digest);
        match self.open(digest)?.take(limit.saturating_add(1)).read_to_end(&mut out) {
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
        match self.encoding(digest)? {
            None => self.refuse_erased(digest).map(|()| None),
            Some(Encoding::Raw) => {
                let path = self.object_path(digest);
                match fs::symlink_metadata(&path) {
                    Ok(m) => Ok(Some(m.len())),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(e).ctx("stat", &path),
                }
            }
            Some(Encoding::Zstd) => {
                let path = self.copy_path(digest, Encoding::Zstd);
                let file = match open_nofollow(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => return Err(e).ctx("open", &path),
                };
                match seekable::logical_size(&file) {
                    Ok(bytes) => Ok(Some(bytes)),
                    Err(e) if e.kind() == io::ErrorKind::InvalidData || e.kind() == io::ErrorKind::UnexpectedEof => {
                        match self.verify_copy(digest, Encoding::Zstd)? {
                            VerifyOutcome::Valid { bytes } => Ok(Some(bytes)),
                            VerifyOutcome::Corrupt { quarantined_as } => Err(CasError::Corrupt { digest: *digest, quarantined_as }),
                            VerifyOutcome::Missing => Ok(None),
                        }
                    }
                    Err(e) => Err(e).ctx("read", &path),
                }
            }
        }
    }

    fn verify(&self, digest: &Digest) -> Result<VerifyOutcome, CasError> {
        let mut result = VerifyOutcome::Missing;
        for encoding in COPIES {
            match self.verify_copy(digest, encoding)? {
                VerifyOutcome::Missing => {}
                valid @ VerifyOutcome::Valid { .. } => result = valid,
                corrupt @ VerifyOutcome::Corrupt { .. } => {
                    if !matches!(result, VerifyOutcome::Valid { .. }) {
                        result = corrupt;
                    }
                }
            }
        }
        if result == VerifyOutcome::Missing {
            self.refuse_erased(digest)?;
        }
        Ok(result)
    }

    fn encoding(&self, digest: &Digest) -> Result<Option<Encoding>, CasError> {
        for encoding in COPIES {
            let path = self.copy_path(digest, encoding);
            match fs::symlink_metadata(&path) {
                Ok(m) if m.file_type().is_file() => return Ok(Some(encoding)),
                Ok(_) => return Err(CasError::UnsafePath(path)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).ctx("stat", &path),
            }
        }
        Ok(None)
    }

    fn representations(&self, digest: &Digest) -> Result<Vec<Representation>, CasError> {
        let mut copies = Vec::new();
        for encoding in COPIES {
            let path = self.copy_path(digest, encoding);
            let file = match open_nofollow(&path) {
                Ok(f) if f.metadata().ctx("stat", &path)?.is_file() => f,
                Ok(_) => return Err(CasError::UnsafePath(path)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path)),
                Err(e) => return Err(e).ctx("open", &path),
            };
            let (physical_sha256, physical_bytes) = match encoding {
                Encoding::Raw => (*digest, file.metadata().ctx("stat", &path)?.len()),
                Encoding::Zstd => {
                    sys::fadvise(&file, Advice::Sequential);
                    Digest::of_reader(&mut &file, self.opts.buffer_bytes).ctx("read", &path)?
                }
            };
            copies.push(Representation { encoding, physical_sha256, physical_bytes, storage_key: self.storage_key(digest, encoding) });
        }
        Ok(copies)
    }

    fn open_physical(&self, digest: &Digest, encoding: Encoding) -> Result<Box<dyn Read + Send>, CasError> {
        self.refuse_erased(digest)?;
        let path = self.copy_path(digest, encoding);
        match open_nofollow(&path) {
            Ok(f) if f.metadata().ctx("stat", &path)?.is_file() => {
                sys::fadvise(&f, Advice::Sequential);
                Ok(Box::new(f))
            }
            Ok(_) => Err(CasError::UnsafePath(path)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(CasError::NotFound(*digest)),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => Err(CasError::UnsafePath(path)),
            Err(e) => Err(e).ctx("open", &path),
        }
    }

    fn put_physical(&self, reader: &mut dyn Read, digest: &Digest, bytes: u64, rep: &Representation) -> Result<(), CasError> {
        self.import_copy(reader, digest, bytes, rep)
    }

    fn erase(&self, digest: &Digest) -> Result<u64, CasError> {
        self.erase_object(digest)
    }
}

/// Every encoding a copy can have, in the order reads prefer them.
pub(super) const COPIES: [Encoding; 2] = [Encoding::Raw, Encoding::Zstd];

impl LocalCas {
    /// Re-hashes the logical bytes of one copy; a corrupt copy (or a planted
    /// symlink) is quarantined.
    pub(super) fn verify_copy(&self, digest: &Digest, encoding: Encoding) -> Result<VerifyOutcome, CasError> {
        let path = self.copy_path(digest, encoding);
        let file = match open_nofollow(&path) {
            Ok(f) => Some(f),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(VerifyOutcome::Missing),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => None,
            Err(e) => return Err(e).ctx("open", &path),
        };
        let mut valid = None;
        if let Some(file) = file.filter(|f| f.metadata().is_ok_and(|m| m.is_file())) {
            sys::fadvise(&file, Advice::Sequential);
            valid = match encoding {
                Encoding::Raw => {
                    let (actual, bytes) = Digest::of_reader(&mut &file, self.opts.buffer_bytes).ctx("read", &path)?;
                    (actual == *digest).then_some(bytes)
                }
                Encoding::Zstd => seekable::check(&file, digest, self.opts.buffer_bytes).ctx("read", &path)?,
            };
            if self.opts.drop_cache {
                sys::fadvise(&file, Advice::DontNeed);
            }
        }
        Ok(match valid {
            Some(bytes) => VerifyOutcome::Valid { bytes },
            None => match self.quarantine_object(&path, digest, encoding)? {
                Some(q) => VerifyOutcome::Corrupt { quarantined_as: q },
                None => VerifyOutcome::Missing,
            },
        })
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
    /// Maps the raw copy of `digest` and verifies it, for random reads of
    /// large objects; a compressed copy cannot be mapped. A corrupt object is quarantined, as by [`ObjectStore::verify`].
    pub fn map_verified(&self, digest: &Digest) -> Result<MappedObject, CasError> {
        self.refuse_erased(digest)?;
        let path = self.object_path(digest);
        let file = match open_nofollow(&path) {
            Ok(f) if f.metadata().ctx("stat", &path)?.is_file() => f,
            Ok(_) => return Err(CasError::UnsafePath(path)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(match self.encoding(digest)? {
                    Some(_) => CasError::NotMappable(*digest),
                    None => CasError::NotFound(*digest),
                });
            }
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
        match self.verify_copy(digest, Encoding::Raw)? {
            VerifyOutcome::Corrupt { quarantined_as } => Err(CasError::Corrupt { digest: *digest, quarantined_as }),
            VerifyOutcome::Missing => Err(CasError::NotFound(*digest)),
            VerifyOutcome::Valid { .. } => Err(io::Error::new(io::ErrorKind::InvalidData, "object changed while mapped")).ctx("mmap", &path),
        }
    }
}

/// Streams an object's logical bytes and fails at EOF if they do not match
/// the digest.
struct VerifyingReader {
    inner: Box<dyn Read + Send>,
    hasher: Option<StreamHasher>,
    expected: Digest,
}

impl Read for VerifyingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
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
