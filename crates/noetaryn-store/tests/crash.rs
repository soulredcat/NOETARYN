// SPDX-License-Identifier: Apache-2.0
//! Crash-window tests: a simulated crash at every step of the publication
//! protocol must leave either no object or a complete valid object, and
//! recovery must restore a clean store without touching published data.

use noetaryn_store::testdata::SyntheticReader;
use noetaryn_store::*;

fn run(point: FaultPoint, encoding: Encoding) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cas");
    let opts = CasOptions { buffer_bytes: 64 << 10, ..CasOptions::default() };
    let survivor = {
        let cas = LocalCas::init(&root, opts.clone()).unwrap();
        let survivor = cas.put_bytes(b"published before the crash").unwrap().digest;
        cas.set_crash_point(Some(point));
        let err = cas.put_encoded(&mut SyntheticReader::new(5, 1 << 20), encoding).unwrap_err();
        assert!(matches!(err, CasError::InjectedCrash(p) if p == point), "{err:?}");
        let expected = Digest::of_reader(&mut SyntheticReader::new(5, 1 << 20), 1 << 16).unwrap().0;
        match point {
            FaultPoint::AfterPublish => assert_eq!(cas.size(&expected).unwrap(), Some(1 << 20)),
            _ => assert_eq!(cas.size(&expected).unwrap(), None, "unpublished data is invisible"),
        }
        survivor
        // dropping the handle releases the shared lock, like process exit
    };
    let report = LocalCas::recover(&root).unwrap();
    let leftover = u64::from(point != FaultPoint::AfterPublish);
    assert_eq!(report.staging_files_removed, leftover);

    let cas = LocalCas::open(&root, opts).unwrap();
    let again = cas.put_encoded(&mut SyntheticReader::new(5, 1 << 20), encoding).unwrap();
    let want = if point == FaultPoint::AfterPublish { PutOutcome::Deduplicated } else { PutOutcome::Stored };
    assert_eq!(again.outcome, want);
    let fsck = cas.fsck(4).unwrap();
    assert!(fsck.is_clean(), "{fsck:?}");
    assert_eq!(fsck.objects_verified, 2);
    assert_eq!(fsck.staging_files, 0);
    assert!(matches!(cas.verify(&survivor).unwrap(), VerifyOutcome::Valid { .. }));
}

#[test]
fn crash_after_staging_write() {
    for encoding in [Encoding::Raw, Encoding::Zstd] {
        run(FaultPoint::AfterStagingWrite, encoding);
    }
}

#[test]
fn crash_after_staging_sync() {
    for encoding in [Encoding::Raw, Encoding::Zstd] {
        run(FaultPoint::AfterStagingSync, encoding);
    }
}

#[test]
fn crash_after_publish_before_directory_sync() {
    for encoding in [Encoding::Raw, Encoding::Zstd] {
        run(FaultPoint::AfterPublish, encoding);
    }
}
