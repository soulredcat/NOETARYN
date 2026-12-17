// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::collections::BTreeMap;


use crate::identity::digest::Digest;
use std::collections::HashMap;

fn leaf(i: u64) -> ObjectRef {
    ObjectRef { role: "shard".into(), sha256: Digest::of(&i.to_le_bytes()), bytes: i }
}

#[test]
fn golden_encoding_and_identity() {
    let mut attrs = BTreeMap::new();
    attrs.insert("source".to_string(), "fixture".to_string());
    let m = Manifest::new(
        ManifestKind::Dataset,
        vec![],
        vec![ObjectRef { role: "train/shard-0".into(), sha256: Digest::of(b"abc"), bytes: 3 }],
        attrs,
    )
    .unwrap();
    let enc = m.encode().unwrap();
    let want = concat!(
        r#"{"attributes":{"source":"fixture"},"format":"noetaryn.manifest","format_version":1,"#,
        r#""kind":"dataset","object_references":[{"bytes":3,"role":"train/shard-0","#,
        r#""sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}],"parent_digests":[]}"#
    );
    assert_eq!(std::str::from_utf8(&enc.bytes).unwrap(), want);
    // Independently computed with Python hashlib over the same bytes.
    assert_eq!(enc.digest.to_hex(), "80cb4b484abd3069ec8beb50b11b5c60898799229269dd57d8628716e85090c4");
    assert_eq!(Manifest::decode_verified(&enc.bytes, &enc.digest).unwrap(), m);
}

#[test]
fn rejects_invalid_manifests() {
    let one = vec![leaf(1)];
    assert!(Manifest::new(ManifestKind::Dataset, vec![], vec![], BTreeMap::new()).is_err());
    let bad_role = vec![ObjectRef { role: "../x".into(), ..leaf(1) }];
    assert!(Manifest::new(ManifestKind::Dataset, vec![], bad_role, BTreeMap::new()).is_err());
    let reserved = vec![ObjectRef { role: SEGMENT_ROLE.into(), ..leaf(1) }];
    assert!(Manifest::new(ManifestKind::Dataset, vec![], reserved, BTreeMap::new()).is_err());
    let mut attrs = BTreeMap::new();
    attrs.insert("noetaryn.leaf_count".into(), "1".into());
    assert!(Manifest::new(ManifestKind::Dataset, vec![], one.clone(), attrs).is_err());
    let mut m = Manifest::new(ManifestKind::Dataset, vec![], one, BTreeMap::new()).unwrap();
    m.parent_digests = vec![Digest::of(b"b"), Digest::of(b"a")];
    m.parent_digests.sort_unstable_by(|a, b| b.cmp(a));
    assert!(m.encode().is_err(), "unsorted parents must not encode");
    let bytes = br#"{"attributes":{},"extra":1,"format":"noetaryn.manifest","format_version":1,"kind":"dataset","object_references":[],"parent_digests":[]}"#;
    assert!(Manifest::decode(bytes).is_err(), "unknown fields must be rejected");
}

#[test]
fn parents_are_canonicalized() {
    let (a, b) = (Digest::of(b"a"), Digest::of(b"b"));
    let m1 = Manifest::new(ManifestKind::Tokens, vec![b, a, b], vec![leaf(1)], BTreeMap::new()).unwrap();
    let m2 = Manifest::new(ManifestKind::Tokens, vec![a, b], vec![leaf(1)], BTreeMap::new()).unwrap();
    assert_eq!(m1.encode().unwrap().digest, m2.encode().unwrap().digest);
}

fn build(n: u64, fanout: usize) -> (EncodedManifest, HashMap<Digest, EncodedManifest>) {
    let mut store = HashMap::new();
    let mut sink = |seg: EncodedManifest| -> Result<(), ManifestError> {
        store.insert(seg.digest, seg);
        Ok(())
    };
    let mut b = SegmentedBuilder::new(ManifestKind::Dataset, vec![Digest::of(b"p")], BTreeMap::new())
        .unwrap()
        .with_max_entries(fanout);
    for i in 0..n {
        b.push(leaf(i), &mut sink).unwrap();
    }
    let root = b.finish(&mut sink).unwrap();
    (root, store)
}

#[test]
fn segmented_tree_preserves_order_and_counts() {
    for (n, fanout, depth) in [(1u64, 4usize, 1usize), (4, 4, 1), (5, 4, 2), (16, 4, 2), (17, 4, 3), (1000, 7, 4)] {
        let (root, store) = build(n, fanout);
        assert_eq!(root.manifest.is_segmented(), depth > 1, "n={n}");
        assert!(root.manifest.object_references.len() <= fanout);
        assert_eq!(root.manifest.parent_digests, vec![Digest::of(b"p")]);
        let mut seen = Vec::new();
        let mut max_level = 0;
        let count = walk_leaves::<ManifestError, _, _>(
            &root.manifest,
            &mut |d| {
                let seg = &store[d];
                assert_eq!(Digest::of(&seg.bytes), *d);
                let m = Manifest::decode_verified(&seg.bytes, d)?;
                max_level = max_level.max(m.segment_level().unwrap());
                Ok(m)
            },
            &mut |r| {
                seen.push(r.bytes);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count, n);
        assert_eq!(seen, (0..n).collect::<Vec<_>>(), "n={n}");
        // depth counts the root; the deepest loaded segment level is depth - 1.
        assert_eq!(max_level as usize, depth - 1, "n={n}");
        if depth > 1 {
            assert_eq!(root.manifest.attributes[ATTR_LEAF_COUNT], n.to_string());
        }
    }
}

#[test]
fn walk_detects_tampered_leaf_count() {
    let (root, store) = build(9, 4);
    let mut m = root.manifest.clone();
    m.attributes.insert(ATTR_LEAF_COUNT.into(), "8".into());
    let res = walk_leaves::<ManifestError, _, _>(&m, &mut |d| Ok(store[d].manifest.clone()), &mut |_| Ok(()));
    assert!(res.is_err());
}
