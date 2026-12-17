// SPDX-License-Identifier: Apache-2.0
//! End-to-end: a 200 000-entry object list stored as a segmented manifest tree
//! in the CAS with the production fan-out, then read back by walking from the
//! pinned root digest. Proves the v1 format scales past one document.

use std::collections::BTreeMap;

use noetaryn_store::manifest::{walk_leaves, MAX_ENTRIES, MAX_MANIFEST_BYTES};
use noetaryn_store::*;

#[test]
fn segmented_manifest_round_trip_through_cas() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let n: u64 = 200_000;
    let mut segments = 0;
    let mut sink = |seg: EncodedManifest| -> Result<(), ManifestError> {
        assert!(seg.bytes.len() <= MAX_MANIFEST_BYTES);
        assert!(seg.manifest.object_references.len() <= MAX_ENTRIES);
        let r = cas.put_bytes(&seg.bytes).map_err(|e| ManifestError::Invalid(e.to_string()))?;
        assert_eq!(r.digest, seg.digest);
        segments += 1;
        Ok(())
    };
    let mut attrs = BTreeMap::new();
    attrs.insert("split".to_string(), "train".to_string());
    let mut builder = SegmentedBuilder::new(ManifestKind::Tokens, vec![], attrs).unwrap();
    for i in 0..n {
        let r = ObjectRef { role: format!("shard/{i:08}"), sha256: Digest::of(&i.to_le_bytes()), bytes: i };
        builder.push(r, &mut sink).unwrap();
    }
    let root = builder.finish(&mut sink).unwrap();
    cas.put_bytes(&root.bytes).unwrap();
    assert_eq!(segments, 4, "200 000 entries / 65 536 per segment");
    assert!(root.manifest.is_segmented());

    let pinned = root.digest;
    let root_back = Manifest::decode_verified(&cas.read_small(&pinned, MAX_MANIFEST_BYTES as u64).unwrap(), &pinned).unwrap();
    let mut next = 0u64;
    let count = walk_leaves::<ManifestError, _, _>(
        &root_back,
        &mut |d| {
            let bytes = cas.read_small(d, MAX_MANIFEST_BYTES as u64).map_err(|e| ManifestError::Invalid(e.to_string()))?;
            Manifest::decode_verified(&bytes, d)
        },
        &mut |r| {
            assert_eq!(r.bytes, next);
            assert_eq!(r.role, format!("shard/{next:08}"));
            next += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(count, n);
}
