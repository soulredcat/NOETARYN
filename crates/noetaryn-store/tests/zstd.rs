// SPDX-License-Identifier: Apache-2.0
//! Logical identity, seekable framing and durable transfer of Zstandard copies.

use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;

use noetaryn_store::testdata::SyntheticReader;
use noetaryn_store::*;

fn store() -> (tempfile::TempDir, LocalCas) {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    (dir, cas)
}

fn compressed(cas: &LocalCas, data: &[u8]) -> PutReceipt {
    cas.put_encoded(&mut &data[..], Encoding::Zstd).unwrap()
}

#[test]
fn seekable_stream_round_trips_and_is_deterministic() {
    let (_dir, cas) = store();
    let (_other, second) = store();
    for size in [0, 1, FRAME_BYTES - 1, FRAME_BYTES, FRAME_BYTES + 1, 3 * FRAME_BYTES + 37] {
        for random in [false, true] {
            let data = if random {
                let mut bytes = Vec::new();
                SyntheticReader::new(19, size as u64).read_to_end(&mut bytes).unwrap();
                bytes
            } else {
                vec![b'x'; size]
            };
            let expected = Digest::of(&data);
            let receipt = compressed(&cas, &data);
            assert_eq!((receipt.digest, receipt.bytes), (expected, size as u64));
            assert_eq!(cas.size(&expected).unwrap(), Some(size as u64));
            assert_eq!(cas.read_small(&expected, size as u64).unwrap(), data);
            if size > 0 {
                assert!(matches!(cas.read_small(&expected, size as u64 - 1), Err(CasError::TooLarge { .. })));
            }
            let mut streamed = Vec::new();
            cas.open(&expected).unwrap().read_to_end(&mut streamed).unwrap();
            assert_eq!(streamed, data);
            assert_eq!(cas.verify(&expected).unwrap(), VerifyOutcome::Valid { bytes: size as u64 });
            assert!(matches!(cas.map_verified(&expected), Err(CasError::NotMappable(d)) if d == expected));
            let path = cas.copy_path(&expected, Encoding::Zstd);
            let physical = fs::read(&path).unwrap();
            assert_eq!(zstd::stream::decode_all(&physical[..]).unwrap(), data);
            let reps = cas.representations(&expected).unwrap();
            assert_eq!(reps.len(), 1);
            assert_eq!((reps[0].encoding, reps[0].physical_sha256, reps[0].physical_bytes),
                (Encoding::Zstd, Digest::of(&physical), physical.len() as u64));
            assert!(reps[0].storage_key.starts_with("objects/sha256-zstd/"));
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o444);
            assert_eq!(compressed(&second, &data).digest, expected);
            assert_eq!(fs::read(second.copy_path(&expected, Encoding::Zstd)).unwrap(), physical);
        }
    }
    assert!(cas.fsck(4).unwrap().is_clean());
}

#[test]
fn raw_preference_dedup_and_physical_transfer_preserve_both_copies() {
    let (_dir, cas) = store();
    let data = vec![b'a'; FRAME_BYTES + 7];
    let raw = cas.put_bytes(b"raw first").unwrap();
    assert_eq!(compressed(&cas, b"raw first").outcome, PutOutcome::Deduplicated);
    assert!(!cas.copy_path(&raw.digest, Encoding::Zstd).exists());
    let encoded = compressed(&cas, &data);
    assert_eq!(compressed(&cas, &data).outcome, PutOutcome::Deduplicated);
    assert_eq!(cas.put_bytes(&data).unwrap().outcome, PutOutcome::Stored);
    assert_eq!(cas.encoding(&encoded.digest).unwrap(), Some(Encoding::Raw));
    assert_eq!(&*cas.map_verified(&encoded.digest).unwrap(), &data);
    let reps = cas.representations(&encoded.digest).unwrap();
    assert_eq!(reps.len(), 2);
    let (_dest_dir, dest) = store();
    for rep in &reps {
        let mut source = cas.open_physical(&encoded.digest, rep.encoding).unwrap();
        dest.put_physical(&mut source, &encoded.digest, encoded.bytes, rep).unwrap();
    }
    assert_eq!(dest.representations(&encoded.digest).unwrap(), reps);
    assert_eq!(dest.fsck(2).unwrap().objects_verified, 2);
    let mut observed = Vec::new();
    cas.scan(|entry| {
        if let ScanEntry::Object { digest, encoding, bytes, .. } = entry {
            if digest == encoded.digest {
                observed.push((encoding, bytes));
            }
        }
        Ok(())
    }).unwrap();
    assert_eq!(observed, reps.iter().map(|rep| (rep.encoding, rep.physical_bytes)).collect::<Vec<_>>());
    assert_eq!(cas.fsck(2).unwrap().objects_verified, 3);
}

#[test]
fn damaged_frames_and_seek_tables_are_quarantined_and_repaired() {
    let (_dir, cas) = store();
    let mut data = vec![b'x'; FRAME_BYTES + 100];
    data[FRAME_BYTES] = b'y';
    let receipt = compressed(&cas, &data);
    let path = cas.copy_path(&receipt.digest, Encoding::Zstd);
    let good = fs::read(&path).unwrap();
    for corruption in 0..3 {
        let mut damaged = good.clone();
        match corruption {
            0 => damaged[8] ^= 0x80,
            1 => { damaged.pop(); }
            // Both entry sizes still sum to the right total, but no longer
            // describe the actual frame boundaries.
            _ => {
                let entry = damaged.len() - 9 - 16;
                let first = u32::from_le_bytes(damaged[entry..entry + 4].try_into().unwrap());
                let second = u32::from_le_bytes(damaged[entry + 8..entry + 12].try_into().unwrap());
                damaged[entry..entry + 4].copy_from_slice(&(first + 1).to_le_bytes());
                damaged[entry + 8..entry + 12].copy_from_slice(&(second - 1).to_le_bytes());
            }
        }
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&path, damaged).unwrap();
        assert_eq!(compressed(&cas, &data).outcome, PutOutcome::Repaired);
        assert_eq!(fs::read(&path).unwrap(), good);
        assert_eq!(cas.verify(&receipt.digest).unwrap(), VerifyOutcome::Valid { bytes: receipt.bytes });
    }
    let quarantined: Vec<_> = fs::read_dir(cas.root().join("quarantine")).unwrap().collect::<Result<_, _>>().unwrap();
    assert_eq!(quarantined.len(), 3);
    assert!(quarantined.iter().all(|q| q.file_name().to_string_lossy().contains(".zst.")));
    cas.put_bytes(&data).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&path, b"wrong").unwrap();
    assert_eq!(cas.verify(&receipt.digest).unwrap(), VerifyOutcome::Valid { bytes: receipt.bytes });
    assert!(!path.exists());
    assert_eq!(cas.read_small(&receipt.digest, receipt.bytes).unwrap(), data);
}

#[test]
fn physical_transfer_refuses_bad_bytes_before_publication() {
    let (_dir, cas) = store();
    let receipt = compressed(&cas, b"source");
    let mut source = fs::read(cas.copy_path(&receipt.digest, Encoding::Zstd)).unwrap();
    let rep = cas.representations(&receipt.digest).unwrap().remove(0);
    let (_other, dest) = store();
    source[5] ^= 1;
    assert!(dest.put_physical(&mut &source[..], &receipt.digest, receipt.bytes, &rep).is_err());
    assert_eq!(dest.size(&receipt.digest).unwrap(), None);
    assert_eq!(dest.fsck(2).unwrap().staging_files, 0);
}

#[test]
fn older_store_opens_and_gains_the_compressed_tree() {
    let (dir, cas) = store();
    let raw = cas.put_bytes(b"older object").unwrap();
    let root = cas.root().to_path_buf();
    drop(cas);
    fs::remove_dir(root.join("objects/sha256-zstd")).unwrap();
    let cas = LocalCas::open(dir.path().join("cas"), CasOptions::default()).unwrap();
    assert_eq!(cas.read_small(&raw.digest, raw.bytes).unwrap(), b"older object");
    assert_eq!(cas.fsck(2).unwrap().objects_verified, 1);
    let encoded = compressed(&cas, b"new object");
    assert!(cas.copy_path(&encoded.digest, Encoding::Zstd).is_file());
    assert_eq!(cas.fsck(2).unwrap().objects_verified, 2);
}
