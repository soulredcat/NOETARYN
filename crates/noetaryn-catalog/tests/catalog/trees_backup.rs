// SPDX-License-Identifier: Apache-2.0
//! Segmented trees, backup and restore, and transport security.

use super::*;
use noetaryn_store::Encoding;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn segmented_trees_publish_bottom_up() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let leaves = env.objects("shard", 10);
    let mut segments = Vec::new();
    let mut sink = |seg: EncodedManifest| -> Result<(), ManifestError> {
        env.cas.put_bytes(&seg.bytes).unwrap();
        segments.push(seg);
        Ok(())
    };
    let mut builder = SegmentedBuilder::new(ManifestKind::Tokens, vec![], BTreeMap::new()).unwrap().with_max_entries(3);
    for leaf in leaves {
        builder.push(leaf, &mut sink).unwrap();
    }
    let root = builder.finish(&mut sink).unwrap();
    assert!(root.manifest.is_segmented());
    assert!(segments.iter().any(|s| s.manifest.is_segmented()), "expected a multi-level tree");

    let e = c.publish(env.store(), &root, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::UnknownSegment(_)), "{e}");
    for seg in &segments {
        c.publish(env.store(), seg, Verification::Full, JOBS).await.unwrap();
    }
    assert!(c.publish(env.store(), &root, Verification::Full, JOBS).await.unwrap().newly_published);
    let back = c.manifest(&root.digest).await.unwrap().unwrap();
    assert!(back.objects.iter().all(|(role, _)| role == SEGMENT_ROLE));
    assert_eq!(c.status().await.unwrap().manifests, segments.len() as u64 + 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn publish_tree_walks_segments_and_resumes() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let mut segments = Vec::new();
    let mut sink = |seg: EncodedManifest| -> Result<(), ManifestError> {
        env.cas.put_bytes(&seg.bytes).unwrap();
        segments.push(seg);
        Ok(())
    };
    let mut builder = SegmentedBuilder::new(ManifestKind::Checkpoint, vec![], BTreeMap::new()).unwrap().with_max_entries(2);
    for leaf in env.objects("tensor", 9) {
        builder.push(leaf, &mut sink).unwrap();
    }
    let root = builder.finish(&mut sink).unwrap();
    env.cas.put_bytes(&root.bytes).unwrap();
    let depth = segments.iter().filter_map(|s| s.manifest.segment_level()).max().unwrap();
    assert!(depth >= 2, "fan-out 2 over 9 leaves must nest");

    // Simulate an interrupted run: only the first segment made it.
    c.publish(env.store(), &segments[0], Verification::Full, JOBS).await.unwrap();
    let receipt = c.publish_tree(env.store(), root.digest, Verification::Full, JOBS).await.unwrap();
    assert!(receipt.newly_published);
    assert_eq!(receipt.manifest, root.digest);
    assert_eq!(c.status().await.unwrap().manifests, segments.len() as u64 + 1);
    let again = c.publish_tree(env.store(), root.digest, Verification::PresenceAndSize, JOBS).await.unwrap();
    assert!(!again.newly_published);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn backup_and_restore_round_trip() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let mut refs = env.objects("corpus", 5);
    let text = b"compressed example document".repeat(8192);
    let compressed = env.cas.put_encoded(&mut &text[..], Encoding::Zstd).unwrap();
    refs.push(ObjectRef { role: "corpus".into(), sha256: compressed.digest, bytes: compressed.bytes });
    let mixed_text = b"two representations of the same document".repeat(8192);
    let mixed = env.cas.put_encoded(&mut &mixed_text[..], Encoding::Zstd).unwrap();
    env.cas.put_bytes(&mixed_text).unwrap();
    refs.push(ObjectRef { role: "corpus".into(), sha256: mixed.digest, bytes: mixed.bytes });
    for r in &refs {
        c.register_object(env.store(), r.sha256).await.unwrap();
        c.record_provenance(&provenance(r.sha256, RightsStatus::Approved)).await.unwrap();
    }
    let data = manifest(ManifestKind::Dataset, vec![], refs.clone());
    c.publish(env.store(), &data, Verification::Full, JOBS).await.unwrap();
    let ckpt = manifest(ManifestKind::Checkpoint, vec![data.digest], env.objects("weights", 2));
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    let uncataloged = env.put("orphan", b"not part of any backup");
    let before = c.status().await.unwrap();
    for receipt in [compressed, mixed] {
        let copies = env.cas.representations(&receipt.digest).unwrap();
        let rows = c.client().query(
            "SELECT encoding, physical_sha256, physical_bytes, storage_key FROM noetaryn.representation WHERE logical_sha256=$1 ORDER BY encoding",
            &[&receipt.digest.to_hex()],
        ).await.unwrap();
        assert_eq!(rows.len(), copies.len());
        for (row, rep) in rows.iter().zip(copies) {
            assert_eq!(row.get::<_, &str>(0), rep.encoding.as_str());
            assert_eq!(row.get::<_, &str>(1), rep.physical_sha256.to_hex());
            assert_eq!(row.get::<_, i64>(2), rep.physical_bytes as i64);
            assert_eq!(row.get::<_, &str>(3), rep.storage_key);
        }
    }

    let out = env.dir.path().join("backup");
    let made = backup::backup(&mut c, env.store(), &out, JOBS).await.unwrap();
    assert_eq!((made.object_count, made.object_bytes), (before.objects, before.object_bytes));
    assert_eq!(made.schema_version, 4);
    assert!(matches!(backup::backup(&mut c, env.store(), &out, JOBS).await.unwrap_err(), CatalogError::Backup(_)));
    assert_eq!(backup::read_backup_manifest(&out).unwrap(), made);

    env.cluster.create_database("restored");
    let target = env.cluster.spec("restored");
    let restored_root = env.dir.path().join("restored-cas");
    let report = backup::restore(&out, &target, &restored_root, JOBS).await.unwrap();
    assert_eq!((report.objects, report.object_bytes, report.schema_version), (before.objects, before.object_bytes, 4));

    let mut r = Catalog::open(&target).await.unwrap();
    assert_eq!(r.status().await.unwrap(), before);
    assert_eq!(r.manifest(&ckpt.digest).await.unwrap(), c.manifest(&ckpt.digest).await.unwrap());
    assert!(r.object_admitted(&refs[0].sha256).await.unwrap());
    let restored: Arc<dyn ObjectStore> = Arc::new(LocalCas::open(&restored_root, CasOptions::default()).unwrap());
    let integrity = r.verify_references(restored.clone(), Verification::Full, JOBS).await.unwrap();
    assert!(integrity.is_clean() && integrity.checked == before.objects, "{integrity:?}");
    assert_eq!(restored.size(&uncataloged.sha256).unwrap(), None, "orphans are not backed up");
    for receipt in [compressed, mixed] {
        assert_eq!(restored.representations(&receipt.digest).unwrap(), env.cas.representations(&receipt.digest).unwrap());
        assert_eq!(restored.read_small(&receipt.digest, receipt.bytes).unwrap(), env.cas.read_small(&receipt.digest, receipt.bytes).unwrap());
    }
    assert_eq!(restored.encoding(&compressed.digest).unwrap(), Some(Encoding::Zstd));

    // Invariants survive the restore (triggers and functions came back).
    let e = CatalogError::from(r.client().batch_execute("DELETE FROM noetaryn.manifest_object").await.unwrap_err());
    assert!(matches!(e, CatalogError::AppendOnly(_)), "{e}");
    let (h1, h2) = (data.digest.to_hex(), ckpt.digest.to_hex());
    let e = CatalogError::from(
        r.client().execute("INSERT INTO noetaryn.manifest_parent VALUES ($1, $2)", &[&h1, &h2]).await.unwrap_err(),
    );
    assert!(matches!(e, CatalogError::LineageCycle(_)), "{e}");
    let more = manifest(ManifestKind::Checkpoint, vec![ckpt.digest], vec![refs[0].clone()]);
    assert!(r.publish(restored.clone(), &more, Verification::Full, JOBS).await.unwrap().newly_published);

    // Restores never overwrite and never trust a tampered dump.
    let e = backup::restore(&out, &target, &env.dir.path().join("again"), JOBS).await.unwrap_err();
    assert!(matches!(&e, CatalogError::Backup(m) if m.contains("already has")), "{e}");
    let dump = out.join("catalog.pgdump");
    let mut bytes = fs::read(&dump).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(&dump, bytes).unwrap();
    env.cluster.create_database("tampered");
    let e = backup::restore(&out, &env.cluster.spec("tampered"), &env.dir.path().join("t"), JOBS).await.unwrap_err();
    assert!(matches!(&e, CatalogError::Backup(m) if m.contains("SHA-256")), "{e}");
}

#[test]
fn plaintext_remote_connections_are_refused() {
    for conninfo in [
        "host=192.0.2.10 dbname=noetaryn user=noetaryn",
        "postgres://noetaryn@db.example.com/noetaryn",
        "host=localhost,203.0.113.7 dbname=noetaryn",
    ] {
        let e = ConnectionSpec::parse(conninfo).unwrap_err();
        assert!(matches!(e, CatalogError::InsecureTransport(_)), "{conninfo}: {e}");
    }
    assert!(ConnectionSpec::parse("host=/run/postgresql dbname=noetaryn").is_ok());
    assert!(ConnectionSpec::parse("host=::1 dbname=noetaryn").is_ok());
}
