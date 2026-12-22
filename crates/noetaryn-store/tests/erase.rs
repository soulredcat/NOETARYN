// SPDX-License-Identifier: Apache-2.0
//! Legal erasure: every copy goes, durably, and the object never returns.

use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;

use noetaryn_store::*;

fn store() -> (tempfile::TempDir, LocalCas) {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    (dir, cas)
}

fn erased<T>(result: Result<T, CasError>, digest: Digest) {
    let error = result.err();
    assert!(matches!(error, Some(CasError::Erased(d)) if d == digest), "{error:?}");
}

#[test]
fn erasure_removes_every_copy_and_refuses_the_object_from_then_on() {
    let (_dir, cas) = store();
    let data = b"a document whose rights were withdrawn ".repeat(4096);
    let kept = cas.put_bytes(b"an unrelated object").unwrap();
    let zstd = cas.put_encoded(&mut &data[..], Encoding::Zstd).unwrap();
    let digest = zstd.digest;
    cas.put_bytes(&data).unwrap();
    assert_eq!(cas.representations(&digest).unwrap().len(), 2);

    // A corrupt raw copy is quarantined under the object's name; erasure finds it too.
    let path = cas.object_path(&digest);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&path, b"bit rot").unwrap();
    assert!(matches!(cas.verify(&digest).unwrap(), VerifyOutcome::Valid { .. }), "the Zstandard copy stays valid");
    cas.put_bytes(&data).unwrap();
    let quarantine = cas.root().join("quarantine");
    assert_eq!(fs::read_dir(&quarantine).unwrap().count(), 1);

    assert_eq!(cas.erase(&digest).unwrap(), 3, "raw, Zstandard and quarantined copies");
    for encoding in [Encoding::Raw, Encoding::Zstd] {
        assert!(!cas.copy_path(&digest, encoding).exists());
        erased(cas.open_physical(&digest, encoding), digest);
    }
    assert_eq!(fs::read_dir(&quarantine).unwrap().count(), 0);
    erased(cas.open(&digest), digest);
    erased(cas.read_small(&digest, u64::MAX), digest);
    erased(cas.size(&digest), digest);
    erased(cas.verify(&digest), digest);
    erased(cas.map_verified(&digest), digest);
    assert_eq!(cas.encoding(&digest).unwrap(), None);
    assert!(cas.representations(&digest).unwrap().is_empty());

    // Re-ingest is refused in every encoding and by exact transfer.
    erased(cas.put_bytes(&data), digest);
    erased(cas.put_encoded(&mut &data[..], Encoding::Zstd), digest);
    let (_source_dir, source) = store();
    source.put_bytes(&data).unwrap();
    let rep = source.representations(&digest).unwrap().remove(0);
    erased(cas.put_physical(&mut source.open_physical(&digest, Encoding::Raw).unwrap(), &digest, data.len() as u64, &rep), digest);
    assert_eq!(fs::read_dir(cas.root().join("staging")).unwrap().count(), 0, "refused puts leave no staging file");

    // Repeating is harmless; scans and checks see only the remaining object.
    assert_eq!(cas.erase(&digest).unwrap(), 0);
    let mut seen = Vec::new();
    cas.scan(|entry| {
        seen.push(entry);
        Ok(())
    })
    .unwrap();
    assert!(matches!(seen.as_slice(), [ScanEntry::Object { digest: d, .. }] if *d == kept.digest), "{seen:?}");
    let report = cas.fsck(2).unwrap();
    assert!(report.is_clean() && report.objects_verified == 1, "{report:?}");
    let mut bytes = Vec::new();
    cas.open(&kept.digest).unwrap().read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"an unrelated object");
}

#[test]
fn interrupted_erasure_is_refused_until_a_repeat_finishes_it() {
    let (_dir, cas) = store();
    let data = b"erased but restored by a crash".to_vec();
    let digest = cas.put_bytes(&data).unwrap().digest;
    let path = cas.object_path(&digest);
    let saved = fs::read(&path).unwrap();
    cas.erase(&digest).unwrap();

    // The marker is durable before any copy is removed: a copy that survived a
    // crash is still refused.
    fs::write(&path, &saved).unwrap();
    erased(cas.open(&digest), digest);
    assert_eq!(cas.encoding(&digest).unwrap(), Some(Encoding::Raw));
    assert_eq!(cas.erase(&digest).unwrap(), 1);
    assert!(!path.exists());
    erased(cas.put_bytes(&data), digest);
}

#[test]
fn stores_without_the_erasure_tree_gain_it_on_first_erasure() {
    let (dir, cas) = store();
    let digest = cas.put_bytes(b"an object in an older store").unwrap().digest;
    drop(cas);
    let tree = dir.path().join("cas/objects/erased-sha256");
    fs::remove_dir(&tree).unwrap();
    let cas = LocalCas::open(dir.path().join("cas"), CasOptions::default()).unwrap();
    assert!(cas.open(&digest).is_ok());
    assert_eq!(cas.erase(&digest).unwrap(), 1);
    assert!(tree.is_dir());
    erased(cas.open(&digest), digest);
    drop(cas);
    let reopened = LocalCas::open(dir.path().join("cas"), CasOptions::default()).unwrap();
    erased(reopened.open(&digest), digest);
}
