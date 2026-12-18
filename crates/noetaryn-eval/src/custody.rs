// SPDX-License-Identifier: Apache-2.0
//! The evaluator's private state directory and its custody checks.
//!
//! The state (signing key, exam seeds, exam items, audit log) lives in one
//! directory owned by the evaluator's own operating-system account with mode
//! 0700. The researcher account may run the installed evaluator binary as
//! that account but cannot read the directory. Every command checks the
//! directory before use and refuses state that is a symlink, owned by
//! another account, or accessible to group or others. Files are created
//! under umask 077.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

/// State directory of an installed evaluator.
pub const DEFAULT_STATE: &str = "/var/lib/noetaryn-eval";
/// Overrides the state directory. `sudo` removes it from the environment, so
/// an evaluator started through the installed privilege rule always uses
/// [`DEFAULT_STATE`]; tests use it to run in a temporary directory.
pub const STATE_ENV: &str = "NOETARYN_EVAL_STATE";

fn denied(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, msg)
}

pub fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// Restricts every file and directory this process creates to its owner.
pub fn restrict_umask() {
    // SAFETY: umask only changes this process's file-creation mask.
    unsafe {
        libc::umask(0o077);
    }
}

fn effective_uid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// Checks that `path` is a real directory owned by this process's effective
/// user and closed to group and others.
pub fn check_private_dir(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(denied(format!("{} is not a directory", path.display())));
    }
    if meta.uid() != effective_uid() {
        return Err(denied(format!("{} is not owned by the evaluator account", path.display())));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(denied(format!("{} must have mode 0700 (found {:o})", path.display(), meta.mode() & 0o7777)));
    }
    Ok(())
}

/// Names used in paths: protocol and role names, labels.
pub fn check_name(kind: &str, name: &str, max: usize) -> io::Result<()> {
    let ok = !name.is_empty()
        && name.len() <= max
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        && name.as_bytes()[0].is_ascii_alphanumeric();
    if ok {
        Ok(())
    } else {
        Err(invalid(format!("{kind} {name:?}: use 1-{max} of a-z, 0-9, '-', '_', starting with a letter or digit")))
    }
}

#[derive(Debug, Clone)]
pub struct State {
    root: PathBuf,
}

impl State {
    /// Opens the state directory from [`STATE_ENV`] or [`DEFAULT_STATE`].
    pub fn open() -> io::Result<Self> {
        let root = std::env::var_os(STATE_ENV).map_or_else(|| PathBuf::from(DEFAULT_STATE), PathBuf::from);
        Self::at(root)
    }

    pub fn at(root: PathBuf) -> io::Result<Self> {
        check_private_dir(&root)?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn key_path(&self) -> PathBuf {
        self.root.join("key").join("evaluator")
    }

    pub fn protocol_dir(&self, name: &str) -> io::Result<PathBuf> {
        check_name("protocol", name, 64)?;
        Ok(self.root.join("protocols").join(name))
    }

    pub fn pool_dir(&self, name: &str) -> io::Result<PathBuf> {
        check_name("pool", name, 64)?;
        Ok(self.root.join("pools").join(name))
    }

    /// Holds the state's exclusive lock until dropped; every command that
    /// changes state takes it.
    pub fn lock(&self) -> io::Result<StateLock> {
        let file = OpenOptions::new().create(true).append(true).mode(0o600).open(self.root.join("lock"))?;
        // SAFETY: flock on a descriptor owned by `file`, which outlives the call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(StateLock { _file: file })
    }
}

/// Exclusive state lock; released when the descriptor closes.
#[derive(Debug)]
pub struct StateLock {
    _file: File,
}

/// Creates `dir` (mode 0700 under the restricted umask) if needed.
pub fn ensure_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    check_private_dir(dir)
}

/// Writes `bytes` to `path` durably: temporary file, fsync, rename, fsync of
/// the directory. Refuses to replace an existing file.
pub fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} already exists", path.display())));
    }
    let dir = path.parent().ok_or_else(|| invalid("path without parent"))?;
    let tmp = dir.join(format!(".{}.tmp", path.file_name().and_then(|n| n.to_str()).unwrap_or("file")));
    {
        let mut f = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    File::open(dir)?.sync_all()
}

/// Appends one line to an append-only log and syncs it.
pub fn append_line(path: &Path, line: &str) -> io::Result<()> {
    if line.contains('\n') {
        return Err(invalid("log lines must not contain newlines"));
    }
    let mut f = OpenOptions::new().create(true).append(true).mode(0o600).open(path)?;
    f.write_all(line.as_bytes())?;
    f.write_all(b"\n")?;
    f.sync_all()
}

/// UTC time as RFC 3339 with second precision.
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3_600, rem % 3_600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn private_directory_checks() {
        restrict_umask();
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("state");
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(State::at(dir.clone()).is_ok());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o750)).unwrap();
        assert!(State::at(dir.clone()).is_err(), "group access refused");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(State::at(link).is_err(), "symlink refused");
        assert!(State::at(tmp.path().join("missing")).is_err());
    }

    #[test]
    fn names_and_writes() {
        assert!(check_name("protocol", "r1", 64).is_ok());
        for bad in ["", "../x", "R1", "-a", "a/b", "a b"] {
            assert!(check_name("protocol", bad, 64).is_err(), "{bad}");
        }
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("f");
        write_new(&p, b"x").unwrap();
        assert!(write_new(&p, b"y").is_err(), "no replacement");
        assert_eq!(fs::read(&p).unwrap(), b"x");
        let t = utc_now();
        assert_eq!(t.len(), 20);
        assert!(t.starts_with("20") && t.ends_with('Z'));
    }
}
