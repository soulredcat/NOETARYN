// SPDX-License-Identifier: Apache-2.0
//! Object paths, staging, streaming ingest with hashing, quarantine and
//! publication of a copy.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use crate::identity::digest::{Digest, StreamHasher};
use crate::platform::sys::{self, Advice};

use super::*;

impl LocalCas {
    /// Path of the raw copy of `d`.
    pub fn object_path(&self, d: &Digest) -> PathBuf {
        self.copy_path(d, Encoding::Raw)
    }

    /// Path of the copy of `d` with `encoding`.
    pub fn copy_path(&self, d: &Digest, encoding: Encoding) -> PathBuf {
        let hex = d.to_hex();
        self.tree(encoding).join(&hex[0..2]).join(&hex[2..4]).join(hex)
    }

    pub(super) fn tree(&self, encoding: Encoding) -> &Path {
        match encoding {
            Encoding::Raw => &self.objects,
            Encoding::Zstd => &self.zstd,
        }
    }

    pub(super) fn storage_key(&self, d: &Digest, encoding: Encoding) -> String {
        let hex = d.to_hex();
        let tree = match encoding {
            Encoding::Raw => OBJECTS_DIR,
            Encoding::Zstd => ZSTD_DIR,
        };
        format!("{tree}/{}/{}/{hex}", &hex[0..2], &hex[2..4])
    }

    /// Ensures the encoding's tree and both fan-out directories of `d` exist
    /// and their entries are durable. A parent is synced the first time this
    /// process touches a directory, even if another thread or process created
    /// it, which closes the window where an object lands in a not-yet-durable
    /// directory. Stores created before the Zstandard tree gain it here.
    pub(super) fn ensure_object_dir(&self, d: &Digest, encoding: Encoding) -> Result<PathBuf, CasError> {
        let b = d.as_bytes();
        let key = (encoding, u16::from_be_bytes([b[0], b[1]]));
        let hex = d.to_hex();
        let tree = self.tree(encoding).to_path_buf();
        let l1 = tree.join(&hex[0..2]);
        let l2 = l1.join(&hex[2..4]);
        if self.durable_dirs.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            return Ok(l2);
        }
        let top = self.root.join("objects");
        for (dir, parent) in [(&tree, &top), (&l1, &tree), (&l2, &l1)] {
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

    pub(super) fn create_staging(&self) -> Result<(PathBuf, File), CasError> {
        let name = format!(
            "put-{}-{}-{}.tmp",
            std::process::id(),
            self.seq.fetch_add(1, Ordering::Relaxed),
            now_nanos()
        );
        let path = self.staging.join(name);
        let file = OpenOptions::new()
            .read(true)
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
    pub(super) fn stream_into(&self, reader: &mut dyn Read, file: &mut File, path: &Path) -> Result<(Digest, u64), CasError> {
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

    pub(super) fn quarantine_object(&self, path: &Path, d: &Digest, encoding: Encoding) -> Result<Option<PathBuf>, CasError> {
        let suffix = match encoding {
            Encoding::Raw => "",
            Encoding::Zstd => ".zst",
        };
        let dest = self.quarantine.join(format!(
            "{}{suffix}.{}.{}.corrupt",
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

    /// Writes a copy of `reader` with `encoding` and publishes it, unless a
    /// valid copy is already in place (a raw copy also serves a compressed
    /// put).
    pub(super) fn put_copy(&self, reader: &mut dyn Read, encoding: Encoding) -> Result<PutReceipt, CasError> {
        let (staging_path, mut file) = self.create_staging()?;
        let mut guard = StagingGuard(Some(staging_path.clone()));
        let (digest, bytes) = match encoding {
            Encoding::Raw => self.stream_into(reader, &mut file, &staging_path)?,
            Encoding::Zstd => self.compress_into(reader, &mut file, &staging_path)?,
        };
        self.finish_staging(file, &staging_path, &mut guard)?;
        self.refuse_erased(&digest)?;
        if encoding != Encoding::Raw && matches!(self.verify_copy(&digest, Encoding::Raw)?, VerifyOutcome::Valid { .. }) {
            let dir = self.ensure_object_dir(&digest, Encoding::Raw)?;
            sys::fsync_dir(&dir).ctx("fsync", &dir)?;
            return Ok(PutReceipt { digest, bytes, outcome: PutOutcome::Deduplicated });
        }
        let outcome = self.publish_copy(digest, encoding, &staging_path, &mut guard)?;
        Ok(PutReceipt { digest, bytes, outcome })
    }

    pub(super) fn finish_staging(&self, file: File, path: &Path, guard: &mut StagingGuard) -> Result<(), CasError> {
        self.fault(FaultPoint::AfterStagingWrite, guard)?;
        file.set_permissions(Permissions::from_mode(0o444)).ctx("chmod", path)?;
        file.sync_all().ctx("fsync", path)?;
        self.fault(FaultPoint::AfterStagingSync, guard)?;
        if self.opts.drop_cache {
            sys::fadvise(&file, Advice::DontNeed);
        }
        Ok(())
    }

    pub(super) fn publish_copy(&self, digest: Digest, encoding: Encoding, staging_path: &Path, guard: &mut StagingGuard) -> Result<PutOutcome, CasError> {
        let dir = self.ensure_object_dir(&digest, encoding)?;
        let target = dir.join(digest.to_hex());
        self.refuse_erased(&digest)?;
        let mut repaired = false;
        for _ in 0..4 {
            match sys::rename_noreplace(staging_path, &target) {
                Ok(()) => {
                    guard.release();
                    self.fault(FaultPoint::AfterPublish, guard)?;
                    sys::fsync_dir(&dir).ctx("fsync", &dir)?;
                    self.withdraw_if_erased(&digest, &target)?;
                    let outcome = if repaired { PutOutcome::Repaired } else { PutOutcome::Stored };
                    return Ok(outcome);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => match self.verify_copy(&digest, encoding)? {
                    VerifyOutcome::Valid { .. } => {
                        sys::fsync_dir(&dir).ctx("fsync", &dir)?;
                        return Ok(PutOutcome::Deduplicated);
                    }
                    VerifyOutcome::Corrupt { .. } => repaired = true,
                    VerifyOutcome::Missing => {}
                },
                Err(e) => return Err(e).ctx("publish", &target),
            }
        }
        Err(CasError::PublishContention(digest))
    }

    /// Ingests a local file as a copy with `encoding`. Symlinks and
    /// non-regular files are refused.
    pub fn put_file(&self, path: &Path, encoding: Encoding) -> Result<PutReceipt, CasError> {
        let file = match open_nofollow(path) {
            Ok(f) => f,
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Err(CasError::UnsafePath(path.to_path_buf())),
            Err(e) => return Err(e).ctx("open", path),
        };
        if !file.metadata().ctx("stat", path)?.is_file() {
            return Err(CasError::UnsafePath(path.to_path_buf()));
        }
        sys::fadvise(&file, Advice::Sequential);
        let receipt = self.put_copy(&mut &file, encoding)?;
        if self.opts.drop_cache {
            sys::fadvise(&file, Advice::DontNeed);
        }
        Ok(receipt)
    }
}
