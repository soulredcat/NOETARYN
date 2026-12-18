// SPDX-License-Identifier: Apache-2.0
//! G0-D acceptance tests for the local CAS: streaming round-trip, exact dedup,
//! concurrent publish, corruption detection, path rejection and recovery.

use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use noetaryn_store::testdata::SyntheticReader;
use noetaryn_store::*;

fn small_buffers() -> CasOptions {
    // 64 KiB buffers force the multi-buffer pipeline on modest test inputs.
    CasOptions { buffer_bytes: 64 << 10, ..CasOptions::default() }
}

fn new_store() -> (tempfile::TempDir, LocalCas) {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), small_buffers()).unwrap();
    (dir, cas)
}

fn digest_of_stream(seed: u64, len: u64) -> Digest {
    Digest::of_reader(&mut SyntheticReader::new(seed, len), 1 << 20).unwrap().0
}

fn count_objects(cas: &LocalCas) -> usize {
    let mut n = 0;
    cas.scan(|e| {
        assert!(matches!(e, ScanEntry::Object { .. }), "unexpected {e:?}");
        n += 1;
        Ok(())
    })
    .unwrap();
    n
}

fn staging_count(cas: &LocalCas) -> usize {
    fs::read_dir(cas.root().join("staging")).unwrap().count()
}

fn make_writable(path: &Path) {
    fs::set_permissions(path, fs::Permissions::from_mode(0o644)).unwrap();
}

#[test]
fn streaming_round_trip_through_the_pipeline() {
    let (_d, cas) = new_store();
    for len in [0u64, 1, 65_535, 65_536, 65_537, 5 * (1 << 20) + 123] {
        let r = cas.put(&mut SyntheticReader::new(len, len)).unwrap();
        assert_eq!(r.bytes, len);
        assert_eq!(r.digest, digest_of_stream(len, len), "len={len}");
        assert_eq!(r.outcome, PutOutcome::Stored);
        let mut back = Vec::new();
        cas.open(&r.digest).unwrap().read_to_end(&mut back).unwrap();
        assert_eq!(Digest::of(&back), r.digest);
        assert_eq!(cas.size(&r.digest).unwrap(), Some(len));
        let mode = fs::metadata(cas.object_path(&r.digest)).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o444, "published objects are read-only");
    }
    assert_eq!(staging_count(&cas), 0);
    assert!(cas.fsck(4).unwrap().is_clean());
}

#[test]
fn empty_object_has_the_well_known_digest() {
    let (_d, cas) = new_store();
    let r = cas.put_bytes(b"").unwrap();
    assert_eq!(r.digest.to_hex(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(cas.read_small(&r.digest, 0).unwrap(), Vec::<u8>::new());
}

#[test]
fn exact_dedup_keeps_one_copy() {
    let (_d, cas) = new_store();
    let a = cas.put(&mut SyntheticReader::new(1, 300_000)).unwrap();
    let b = cas.put(&mut SyntheticReader::new(1, 300_000)).unwrap();
    assert_eq!((a.outcome, b.outcome), (PutOutcome::Stored, PutOutcome::Deduplicated));
    assert_eq!(a.digest, b.digest);
    assert_eq!(count_objects(&cas), 1);
    assert_eq!(staging_count(&cas), 0);
}

#[test]
fn concurrent_publish_of_identical_content() {
    let (_d, cas) = new_store();
    let cas = Arc::new(cas);
    let outcomes: Vec<PutReceipt> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..16)
            .map(|_| s.spawn(|| cas.put(&mut SyntheticReader::new(42, 1 << 20)).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let stored = outcomes.iter().filter(|r| r.outcome == PutOutcome::Stored).count();
    assert_eq!(stored, 1, "exactly one writer publishes; the rest deduplicate");
    assert!(outcomes.iter().all(|r| r.digest == outcomes[0].digest));
    assert_eq!(count_objects(&cas), 1);
    assert_eq!(staging_count(&cas), 0);
}

#[test]
fn concurrent_publish_of_distinct_content() {
    let (_d, cas) = new_store();
    std::thread::scope(|s| {
        for t in 0..16u64 {
            let cas = &cas;
            s.spawn(move || {
                for i in 0..8u64 {
                    cas.put(&mut SyntheticReader::new(t * 100 + i, 200_000 + i)).unwrap();
                }
            });
        }
    });
    let report = cas.fsck(8).unwrap();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.objects_verified, 128);
    assert_eq!(report.staging_files, 0);
}

/// Many small puts from many threads: every fourth object is written by all
/// sixteen threads at once, so new and duplicate objects publish side by side.
#[test]
fn concurrent_small_puts_with_shared_duplicates() {
    let (_d, cas) = new_store();
    let seed = |t: u64, i: u64| if i.is_multiple_of(4) { 7_000 + i } else { t * 1_000 + i };
    let receipts: Vec<(u64, u64, PutReceipt)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..16u64)
            .map(|t| {
                let cas = &cas;
                s.spawn(move || (0..64u64).map(|i| (seed(t, i), 1_000 + i, cas.put(&mut SyntheticReader::new(seed(t, i), 1_000 + i)).unwrap())).collect::<Vec<_>>())
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert!(receipts.iter().all(|(seed, len, r)| r.digest == digest_of_stream(*seed, *len) && r.bytes == *len));
    let count = |o: PutOutcome| receipts.iter().filter(|(_, _, r)| r.outcome == o).count();
    assert_eq!((count(PutOutcome::Stored), count(PutOutcome::Deduplicated)), (16 * 48 + 16, 16 * 15));
    let report = cas.fsck(8).unwrap();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!((report.objects_verified, report.staging_files), (16 * 48 + 16, 0));
}

#[test]
fn corruption_is_detected_quarantined_and_repaired() {
    let (_d, cas) = new_store();
    let r = cas.put(&mut SyntheticReader::new(9, 100_000)).unwrap();
    let path = cas.object_path(&r.digest);
    make_writable(&path);
    let mut bytes = fs::read(&path).unwrap();
    bytes[50_000] ^= 0x01;
    fs::write(&path, &bytes).unwrap();

    // Streaming readers fail at EOF.
    let mut sink = Vec::new();
    let err = cas.open(&r.digest).unwrap().read_to_end(&mut sink).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Re-ingesting the good bytes quarantines the bad copy and repairs it.
    let again = cas.put(&mut SyntheticReader::new(9, 100_000)).unwrap();
    assert_eq!(again.outcome, PutOutcome::Repaired);
    assert_eq!(fs::read_dir(cas.root().join("quarantine")).unwrap().count(), 1);
    assert!(matches!(cas.verify(&r.digest).unwrap(), VerifyOutcome::Valid { bytes: 100_000 }));

    // read_small and fsck also detect and quarantine.
    let path = cas.object_path(&r.digest);
    make_writable(&path);
    fs::write(&path, b"tampered").unwrap();
    assert!(matches!(cas.read_small(&r.digest, 1 << 20), Err(CasError::Corrupt { .. })));
    assert_eq!(cas.size(&r.digest).unwrap(), None);
    let other = cas.put_bytes(b"other").unwrap();
    let opath = cas.object_path(&other.digest);
    make_writable(&opath);
    fs::write(&opath, b"0ther").unwrap();
    let report = cas.fsck(2).unwrap();
    assert_eq!(report.corrupt.len(), 1);
    assert_eq!(report.corrupt[0].0, other.digest);
    assert_eq!(fs::read_dir(cas.root().join("quarantine")).unwrap().count(), 3);
}

#[test]
fn mappings_are_verified_and_corrupt_objects_quarantined() {
    let (_d, cas) = new_store();
    let r = cas.put(&mut SyntheticReader::new(4, 300_000)).unwrap();
    let mut want = Vec::new();
    cas.open(&r.digest).unwrap().read_to_end(&mut want).unwrap();
    assert_eq!(&*cas.map_verified(&r.digest).unwrap(), want.as_slice());
    let empty = cas.put_bytes(b"").unwrap();
    assert!(cas.map_verified(&empty.digest).unwrap().is_empty());
    assert!(matches!(cas.map_verified(&Digest::of(b"absent")), Err(CasError::NotFound(_))));
    let path = cas.object_path(&r.digest);
    make_writable(&path);
    want[123_456] ^= 0x80;
    fs::write(&path, &want).unwrap();
    assert!(matches!(cas.map_verified(&r.digest), Err(CasError::Corrupt { .. })));
    assert_eq!(cas.size(&r.digest).unwrap(), None, "the corrupt copy is quarantined");
}

#[test]
fn planted_symlinks_are_never_trusted() {
    let (dir, cas) = new_store();
    let good = cas.put_bytes(b"genuine").unwrap();
    let decoy = dir.path().join("decoy");
    fs::write(&decoy, b"genuine").unwrap();
    // Replace the object with a symlink to a file holding the right bytes.
    let path = cas.object_path(&good.digest);
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(&decoy, &path).unwrap();
    assert!(matches!(cas.size(&good.digest), Err(CasError::UnsafePath(_))));
    assert!(matches!(cas.open(&good.digest), Err(CasError::UnsafePath(_))));
    assert!(matches!(cas.verify(&good.digest).unwrap(), VerifyOutcome::Corrupt { .. }));
    assert_eq!(fs::read(&decoy).unwrap(), b"genuine", "symlink target is untouched");
}

#[test]
fn unsafe_inputs_and_roots_are_rejected() {
    let (dir, cas) = new_store();
    let real = dir.path().join("real");
    fs::write(&real, b"data").unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(matches!(cas.put_file(&link, Encoding::Raw), Err(CasError::UnsafePath(_))));
    assert!(matches!(cas.put_file(dir.path(), Encoding::Raw), Err(CasError::UnsafePath(_))));
    assert_eq!(cas.put_file(&real, Encoding::Raw).unwrap().digest, Digest::of(b"data"));

    let other = dir.path().join("not-a-cas");
    fs::create_dir(&other).unwrap();
    fs::write(other.join("keep.txt"), b"x").unwrap();
    assert!(matches!(LocalCas::init(&other, CasOptions::default()), Err(CasError::NotACasRoot(_))));
    assert!(matches!(LocalCas::open(&other, CasOptions::default()), Err(CasError::NotACasRoot(_))));
    assert_eq!(fs::read_dir(&other).unwrap().count(), 1, "foreign directory left untouched");

    let root_link = dir.path().join("cas-link");
    std::os::unix::fs::symlink(cas.root(), &root_link).unwrap();
    assert!(matches!(LocalCas::open(&root_link, CasOptions::default()), Err(CasError::UnsafePath(_))));
}

#[test]
fn strays_are_reported_not_deleted() {
    let (_d, cas) = new_store();
    let r = cas.put_bytes(b"x").unwrap();
    let objects = cas.root().join("objects/sha256");
    fs::write(objects.join("zz"), b"junk").unwrap();
    let hex = r.digest.to_hex();
    let leaf = objects.join(&hex[0..2]).join(&hex[2..4]);
    fs::write(leaf.join("not-a-digest"), b"junk").unwrap();
    let report = cas.fsck(2).unwrap();
    assert_eq!(report.objects_verified, 1);
    assert_eq!(report.strays.len(), 2);
    assert!(report.strays.iter().all(|p| p.exists()));
}

#[test]
fn recovery_needs_exclusive_access_and_cleans_staging() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cas");
    let cas = LocalCas::init(&root, CasOptions::default()).unwrap();
    fs::write(root.join("staging/put-1-2-3.tmp"), vec![0u8; 1000]).unwrap();
    assert!(matches!(LocalCas::recover(&root), Err(CasError::Busy(_))));
    drop(cas);
    let report = LocalCas::recover(&root).unwrap();
    assert_eq!(report, RecoveryReport { staging_files_removed: 1, staging_bytes_removed: 1000 });
    let cas = LocalCas::open(&root, CasOptions::default()).unwrap();
    assert_eq!(cas.fsck(1).unwrap().staging_files, 0);
}

#[test]
fn reopen_and_storage_keys() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cas");
    let d = LocalCas::init(&root, CasOptions::default()).unwrap().put_bytes(b"abc").unwrap().digest;
    let cas = LocalCas::init(&root, CasOptions::default()).unwrap(); // idempotent
    let reps = cas.representations(&d).unwrap();
    assert_eq!(reps.len(), 1);
    let rep = &reps[0];
    assert_eq!((rep.encoding, rep.physical_sha256, rep.physical_bytes), (Encoding::Raw, d, 3));
    assert_eq!(rep.storage_key, "objects/sha256/ba/78/ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(cas.read_small(&d, 3).unwrap(), b"abc");
    assert!(matches!(cas.read_small(&d, 2), Err(CasError::TooLarge { .. })));
    assert!(matches!(cas.open(&Digest::of(b"missing")), Err(CasError::NotFound(_))));
}
