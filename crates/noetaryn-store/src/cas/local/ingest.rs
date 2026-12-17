// SPDX-License-Identifier: Apache-2.0
//! Object paths, staging, streaming ingest with hashing, quarantine and
//! file publication.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use crate::identity::digest::{Digest, StreamHasher};
use crate::platform::sys::{self, Advice};

use super::*;

impl LocalCas {
    pub fn object_path(&self, d: &Digest) -> PathBuf {
        let hex = d.to_hex();
        self.objects.join(&hex[0..2]).join(&hex[2..4]).join(hex)
    }

    /// Ensures both fan-out directories of `d` exist and their entries are
    /// durable. The parent is synced the first time this process touches a
    /// directory, even if another thread or process created it, which closes
    /// the window where an object lands in a not-yet-durable directory.
    pub(super) fn ensure_object_dir(&self, d: &Digest) -> Result<PathBuf, CasError> {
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

    pub(super) fn create_staging(&self) -> Result<(PathBuf, File), CasError> {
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

    pub(super) fn quarantine_object(&self, path: &Path, d: &Digest) -> Result<Option<PathBuf>, CasError> {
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
}
