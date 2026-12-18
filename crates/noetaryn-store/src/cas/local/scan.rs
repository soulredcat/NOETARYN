// SPDX-License-Identifier: Apache-2.0
//! Enumerating stored copies and the parallel consistency check (fsck).

use std::fs::{self};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use crate::identity::digest::Digest;
use crate::platform::parallel;

use super::*;

impl LocalCas {
    /// Walks the raw tree, then the Zstandard tree, in directory order with
    /// O(1) memory per entry.
    pub fn scan(&self, mut visit: impl FnMut(ScanEntry) -> Result<(), CasError>) -> Result<(), CasError> {
        for encoding in [Encoding::Raw, Encoding::Zstd] {
            self.scan_tree(encoding, &mut visit)?;
        }
        Ok(())
    }

    fn scan_tree(&self, encoding: Encoding, visit: &mut impl FnMut(ScanEntry) -> Result<(), CasError>) -> Result<(), CasError> {
        let is_hex2 = |n: &str| n.len() == 2 && n.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
        let tree = self.tree(encoding);
        let entries = match fs::read_dir(tree) {
            Ok(entries) => entries,
            // Stores created before the Zstandard tree gain it on their first
            // compressed put.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && encoding == Encoding::Zstd => return Ok(()),
            Err(e) => return Err(e).ctx("list", tree),
        };
        let mut l1s: Vec<_> = entries.collect::<Result<_, _>>().ctx("list", tree)?;
        l1s.sort_by_key(|e| e.file_name());
        for l1 in l1s {
            let (p1, n1) = (l1.path(), l1.file_name().to_string_lossy().into_owned());
            if !is_hex2(&n1) || !l1.file_type().ctx("stat", &p1)?.is_dir() {
                visit(ScanEntry::Stray(p1))?;
                continue;
            }
            let mut l2s: Vec<_> = fs::read_dir(&p1).ctx("list", &p1)?.collect::<Result<_, _>>().ctx("list", &p1)?;
            l2s.sort_by_key(|e| e.file_name());
            for l2 in l2s {
                let (p2, n2) = (l2.path(), l2.file_name().to_string_lossy().into_owned());
                if !is_hex2(&n2) || !l2.file_type().ctx("stat", &p2)?.is_dir() {
                    visit(ScanEntry::Stray(p2))?;
                    continue;
                }
                for obj in fs::read_dir(&p2).ctx("list", &p2)? {
                    let obj = obj.ctx("list", &p2)?;
                    let path = obj.path();
                    let name = obj.file_name().to_string_lossy().into_owned();
                    let meta = obj.metadata().ctx("stat", &path)?;
                    match Digest::parse_hex(&name) {
                        Ok(d) if meta.file_type().is_file() && name[0..2] == n1 && name[2..4] == n2 => {
                            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
                            visit(ScanEntry::Object { digest: d, encoding, bytes: meta.len(), modified })?;
                        }
                        _ => visit(ScanEntry::Stray(path))?,
                    }
                }
            }
        }
        Ok(())
    }

    /// Verifies every stored copy with `jobs` parallel workers. Corrupt
    /// copies are quarantined; strays are reported, never deleted.
    pub fn fsck(&self, jobs: usize) -> Result<FsckReport, CasError> {
        fn lock(r: &Mutex<FsckReport>) -> std::sync::MutexGuard<'_, FsckReport> {
            r.lock().unwrap_or_else(|e| e.into_inner())
        }
        let report = Mutex::new(FsckReport::default());
        parallel::run_pool(
            jobs,
            |emit| {
                self.scan(|entry| {
                    match entry {
                        ScanEntry::Object { digest, encoding, .. } => {
                            emit((digest, encoding));
                        }
                        ScanEntry::Stray(p) => lock(&report).strays.push(p),
                    }
                    Ok(())
                })
            },
            |(digest, encoding)| {
                let outcome = self.verify_copy(&digest, encoding)?;
                let mut r = lock(&report);
                match outcome {
                    VerifyOutcome::Valid { bytes } => {
                        r.objects_verified += 1;
                        r.bytes_verified += bytes;
                    }
                    VerifyOutcome::Missing => r.vanished += 1,
                    VerifyOutcome::Corrupt { quarantined_as } => r.corrupt.push((digest, quarantined_as)),
                }
                Ok(())
            },
        )?;
        let mut report = report.into_inner().unwrap_or_else(|e| e.into_inner());
        report.staging_files = fs::read_dir(&self.staging).ctx("list", &self.staging)?.count() as u64;
        report.corrupt.sort();
        report.strays.sort();
        Ok(report)
    }
}
