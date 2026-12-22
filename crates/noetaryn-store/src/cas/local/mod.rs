// SPDX-License-Identifier: Apache-2.0
//! [`LocalCas`]: the POSIX object store. Opening and recovery are in
//! `open`, streaming ingest and publication in `ingest`, the Zstandard
//! representation in `seekable`, scanning and consistency checks in `scan`,
//! verified reads in `read`, exact physical transfers in `transfer`, and
//! legal erasure in `erase`.

mod erase;
mod ingest;
mod open;
mod read;
mod scan;
mod seekable;
mod transfer;

pub use read::MappedObject;
pub use seekable::FRAME_BYTES;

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
const CAS_FORMAT: &str = "noetaryn-cas\nformat_version=1\nidentity=sha256\nencoding=raw\nlayout=objects/sha256/<first2>/<next2>/<64hex>\n";
const LOCK_FILE: &str = "LOCK";
const OBJECTS_DIR: &str = "objects/sha256";
const ZSTD_DIR: &str = "objects/sha256-zstd";
const ERASED_DIR: &str = "objects/erased-sha256";

#[derive(Debug)]
pub struct LocalCas {
    root: PathBuf,
    objects: PathBuf,
    zstd: PathBuf,
    erased: PathBuf,
    staging: PathBuf,
    quarantine: PathBuf,
    opts: CasOptions,
    _lock: File,
    durable_dirs: Mutex<HashSet<(Encoding, u16)>>,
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
    OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)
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
