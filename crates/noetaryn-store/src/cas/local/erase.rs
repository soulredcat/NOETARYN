// SPDX-License-Identifier: Apache-2.0
//! Legal erasure. A durable marker under `objects/erased-sha256` is written
//! first, so an interrupted erasure already refuses reads and new copies;
//! then every copy and every quarantined copy of the object is unlinked and
//! each affected directory synced. Publication checks the marker before and
//! after its rename, so a copy that races an erasure is removed either by the
//! erasure or by the publisher itself.

use std::fs::{self, OpenOptions};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use crate::identity::digest::Digest;
use crate::platform::sys;

use super::read::COPIES;
use super::*;

impl LocalCas {
    fn erasure_marker(&self, d: &Digest) -> PathBuf {
        let hex = d.to_hex();
        self.erased.join(&hex[0..2]).join(&hex[2..4]).join(hex)
    }

    /// Refuses an object whose erasure has begun.
    pub(super) fn refuse_erased(&self, d: &Digest) -> Result<(), CasError> {
        let marker = self.erasure_marker(d);
        match fs::symlink_metadata(&marker) {
            Ok(_) => Err(CasError::Erased(*d)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e).ctx("stat", &marker),
        }
    }

    /// Removes a copy published after an erasure began, then refuses it.
    pub(super) fn withdraw_if_erased(&self, d: &Digest, target: &Path) -> Result<(), CasError> {
        let Err(refused) = self.refuse_erased(d) else {
            return Ok(());
        };
        match fs::remove_file(target) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).ctx("erase", target),
        }
        if let Some(dir) = target.parent() {
            sys::fsync_dir(dir).ctx("fsync", dir)?;
        }
        Err(refused)
    }

    /// Erases every copy of `d`; returns the number of files removed. Safe to
    /// repeat: a later call finishes an interrupted erasure.
    pub(super) fn erase_object(&self, d: &Digest) -> Result<u64, CasError> {
        let marker = self.erasure_marker(d);
        let l2 = marker.parent().map(Path::to_path_buf).unwrap_or_default();
        let l1 = l2.parent().map(Path::to_path_buf).unwrap_or_default();
        let top = self.root.join("objects");
        for (dir, parent) in [(&self.erased, &top), (&l1, &self.erased), (&l2, &l1)] {
            match fs::create_dir(dir) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => reject_symlink_root(dir)?,
                Err(e) => return Err(e).ctx("create", dir),
            }
            sys::fsync_dir(parent).ctx("fsync", parent)?;
        }
        match OpenOptions::new().write(true).create_new(true).mode(0o444).custom_flags(libc::O_NOFOLLOW).open(&marker) {
            Ok(file) => file.sync_all().ctx("fsync", &marker)?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e).ctx("create", &marker),
        }
        sys::fsync_dir(&l2).ctx("fsync", &l2)?;

        let mut removed = 0;
        for encoding in COPIES {
            let path = self.copy_path(d, encoding);
            match fs::remove_file(&path) {
                Ok(()) => {
                    removed += 1;
                    if let Some(dir) = path.parent() {
                        sys::fsync_dir(dir).ctx("fsync", dir)?;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).ctx("erase", &path),
            }
        }
        // Quarantined copies are named `<hex>.<...>.corrupt` (raw) and
        // `<hex>.zst.<...>.corrupt` (Zstandard).
        let prefix = format!("{}.", d.to_hex());
        let mut quarantined = 0;
        for entry in fs::read_dir(&self.quarantine).ctx("list", &self.quarantine)? {
            let entry = entry.ctx("list", &self.quarantine)?;
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let path = entry.path();
                match fs::remove_file(&path) {
                    Ok(()) => quarantined += 1,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e).ctx("erase", &path),
                }
            }
        }
        if quarantined > 0 {
            sys::fsync_dir(&self.quarantine).ctx("fsync", &self.quarantine)?;
        }
        Ok(removed + quarantined)
    }
}
