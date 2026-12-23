// SPDX-License-Identifier: Apache-2.0
//! Thin wrappers over mature POSIX/Linux system calls used by the CAS:
//! `renameat2(RENAME_NOREPLACE)`, `flock`, `posix_fadvise`, `statvfs`,
//! `getrusage` and `/proc/self/io`. All `unsafe` code of the crate lives in this module.

use std::ffi::CString;
use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;

fn c_path(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))
}

/// Atomically moves `from` to `to` and fails with `AlreadyExists` instead of
/// replacing an existing `to`. Falls back to `link` + `unlink` (also atomic
/// and non-replacing) on filesystems without `renameat2` flag support.
pub fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    let (src, dst) = (c_path(from)?, c_path(to)?);
    // SAFETY: `src` and `dst` are valid NUL-terminated strings that outlive the
    // call; AT_FDCWD makes the kernel resolve them like ordinary paths.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EINVAL) | Some(libc::ENOSYS) => {
            std::fs::hard_link(from, to)?;
            // A leftover staging name is harmless; recovery removes it.
            let _ = std::fs::remove_file(from);
            Ok(())
        }
        _ => Err(err),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockMode {
    Shared,
    Exclusive,
}

/// Non-blocking advisory `flock`. Returns `Ok(false)` when another open file
/// description holds a conflicting lock.
pub fn try_flock(file: &File, mode: LockMode) -> io::Result<bool> {
    let op = match mode {
        LockMode::Shared => libc::LOCK_SH,
        LockMode::Exclusive => libc::LOCK_EX,
    } | libc::LOCK_NB;
    loop {
        // SAFETY: the descriptor is owned by `file` and stays open for the call.
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EWOULDBLOCK) => return Ok(false),
            _ => return Err(err),
        }
    }
}

/// Makes directory entry changes (create, rename) durable.
pub fn fsync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

#[derive(Debug, Clone, Copy)]
pub enum Advice {
    Sequential,
    DontNeed,
}

/// Best-effort page cache hint; errors are ignored because advice never
/// changes correctness.
pub fn fadvise(file: &File, advice: Advice) {
    let adv = match advice {
        Advice::Sequential => libc::POSIX_FADV_SEQUENTIAL,
        Advice::DontNeed => libc::POSIX_FADV_DONTNEED,
    };
    // SAFETY: valid open descriptor; offset 0 and length 0 cover the whole file.
    let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, adv) };
}

/// Bytes an unprivileged process can still write to the filesystem that holds
/// `path`.
pub fn available_bytes(path: &Path) -> io::Result<u64> {
    let c = c_path(path)?;
    let mut fs = MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `c` is NUL-terminated and `fs` points to writable memory large
    // enough for `statvfs`.
    if unsafe { libc::statvfs(c.as_ptr(), fs.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: statvfs succeeded and initialized the structure.
    let fs = unsafe { fs.assume_init() };
    Ok(fs.f_bavail.saturating_mul(fs.f_frsize))
}

/// Process resource usage as reported by the kernel.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct ResourceUsage {
    pub user_cpu_seconds: f64,
    pub system_cpu_seconds: f64,
    /// Peak resident set size of the whole process lifetime (`ru_maxrss`).
    pub peak_rss_bytes: u64,
    /// Bytes the process caused to be fetched from / sent to storage
    /// (`/proc/self/io` read_bytes / write_bytes; page cache hits excluded).
    pub storage_read_bytes: u64,
    pub storage_write_bytes: u64,
}

pub fn resource_usage() -> io::Result<ResourceUsage> {
    let mut ru = MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` points to writable memory large enough for `rusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: getrusage succeeded and initialized the structure.
    let ru = unsafe { ru.assume_init() };
    let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    let (mut read_bytes, mut write_bytes) = (0, 0);
    if let Ok(text) = std::fs::read_to_string("/proc/self/io") {
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("read_bytes: ") {
                read_bytes = v.trim().parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("write_bytes: ") {
                write_bytes = v.trim().parse().unwrap_or(0);
            }
        }
    }
    Ok(ResourceUsage {
        user_cpu_seconds: secs(ru.ru_utime),
        system_cpu_seconds: secs(ru.ru_stime),
        peak_rss_bytes: (ru.ru_maxrss as u64).saturating_mul(1024),
        storage_read_bytes: read_bytes,
        storage_write_bytes: write_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rename_noreplace_never_replaces() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        std::fs::write(&a, b"one").unwrap();
        std::fs::write(&b, b"two").unwrap();
        let err = rename_noreplace(&a, &b).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&b).unwrap(), b"two");
        std::fs::remove_file(&b).unwrap();
        rename_noreplace(&a, &b).unwrap();
        assert!(!a.exists());
        assert_eq!(std::fs::read(&b).unwrap(), b"one");
    }

    #[test]
    fn flock_conflicts_between_descriptions() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("LOCK");
        let f1 = File::create(&p).unwrap();
        let f2 = File::open(&p).unwrap();
        let f3 = File::open(&p).unwrap();
        assert!(try_flock(&f1, LockMode::Shared).unwrap());
        assert!(try_flock(&f2, LockMode::Shared).unwrap());
        assert!(!try_flock(&f3, LockMode::Exclusive).unwrap());
        drop((f1, f2));
        assert!(try_flock(&f3, LockMode::Exclusive).unwrap());
    }

    #[test]
    fn available_bytes_reads_the_filesystem_of_a_path() {
        let dir = tempfile::tempdir().unwrap();
        assert!(available_bytes(dir.path()).unwrap() > 0);
        assert_eq!(available_bytes(&dir.path().join("absent")).unwrap_err().kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn resource_usage_reports_memory() {
        let ru = resource_usage().unwrap();
        assert!(ru.peak_rss_bytes > 0);
    }
}
