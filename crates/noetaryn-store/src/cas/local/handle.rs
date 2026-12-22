// SPDX-License-Identifier: Apache-2.0
//! The [`LocalCas`] handle and what its operations share: the store's
//! layout names, the staging-file guard and safe file primitives.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

pub const CAS_FORMAT_FILE: &str = "CAS_FORMAT";
pub(super) const CAS_FORMAT: &str = "noetaryn-cas\nformat_version=1\nidentity=sha256\nencoding=raw\nlayout=objects/sha256/<first2>/<next2>/<64hex>\n";
pub(super) const LOCK_FILE: &str = "LOCK";
pub(super) const OBJECTS_DIR: &str = "objects/sha256";
pub(super) const ZSTD_DIR: &str = "objects/sha256-zstd";
pub(super) const ERASED_DIR: &str = "objects/erased-sha256";

#[derive(Debug)]
pub struct LocalCas {
    pub(super) root: PathBuf,
    pub(super) objects: PathBuf,
    pub(super) zstd: PathBuf,
    pub(super) erased: PathBuf,
    pub(super) staging: PathBuf,
    pub(super) quarantine: PathBuf,
    pub(super) opts: CasOptions,
    pub(super) _lock: File,
    pub(super) durable_dirs: Mutex<HashSet<(Encoding, u16)>>,
    pub(super) seq: AtomicU64,
    #[cfg(feature = "fault-injection")]
    pub(super) crash_at: Mutex<Option<FaultPoint>>,
}

/// Removes a staging file unless disarmed (published) or leaked (simulated crash).
pub(super) struct StagingGuard(pub(super) Option<PathBuf>);

impl StagingGuard {
    pub(super) fn release(&mut self) {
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

pub(super) fn now_nanos() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}

pub(super) fn reject_symlink_root(root: &Path) -> Result<(), CasError> {
    match fs::symlink_metadata(root) {
        Ok(m) if m.file_type().is_symlink() || !m.is_dir() => Err(CasError::UnsafePath(root.to_path_buf())),
        Ok(_) => Ok(()),
        Err(e) => Err(e).ctx("stat", root),
    }
}

pub(super) fn open_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)
}

/// Reads until `buf` is full or EOF; returns the number of bytes read.
pub(super) fn read_full(reader: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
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
