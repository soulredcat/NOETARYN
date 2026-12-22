// SPDX-License-Identifier: Apache-2.0
//! Creating, opening (with the store lock) and recovering a store.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Mutex;

use crate::platform::sys::{self, LockMode};

use super::*;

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
        for sub in ["objects", OBJECTS_DIR, ZSTD_DIR, ERASED_DIR, "staging", "quarantine"] {
            let p = root.join(sub);
            match fs::create_dir(&p) {
                Ok(()) => {},
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => reject_symlink_root(&p)?,
                Err(e) => return Err(e).ctx("create", &p),
            }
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

    pub(super) fn open_with_lock(root: &Path, opts: CasOptions, mode: LockMode) -> Result<Self, CasError> {
        reject_symlink_root(root)?;
        let marker = root.join(CAS_FORMAT_FILE);
        match fs::read_to_string(&marker) {
            Ok(text) if text == CAS_FORMAT => {}
            _ => return Err(CasError::NotACasRoot(root.to_path_buf())),
        }
        for sub in ["objects", OBJECTS_DIR, "staging", "quarantine"] {
            reject_symlink_root(&root.join(sub))?;
        }
        // Stores created before these trees gain them on first use.
        for alternate in [root.join(ZSTD_DIR), root.join(ERASED_DIR)] {
            match fs::symlink_metadata(&alternate) {
                Ok(_) => reject_symlink_root(&alternate)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {},
                Err(e) => return Err(e).ctx("stat", &alternate),
            }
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
            zstd: root.join(ZSTD_DIR),
            erased: root.join(ERASED_DIR),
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
    pub(super) fn fault(&self, point: FaultPoint, guard: &mut StagingGuard) -> Result<(), CasError> {
        #[cfg(feature = "fault-injection")]
        if *self.crash_at.lock().unwrap_or_else(|e| e.into_inner()) == Some(point) {
            guard.release(); // a crashed process leaves its staging file behind
            return Err(CasError::InjectedCrash(point));
        }
        let _ = (point, guard);
        Ok(())
    }
}
