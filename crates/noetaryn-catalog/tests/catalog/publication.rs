// SPDX-License-Identifier: Apache-2.0
//! Publication: idempotence, concurrency, lineage and failure atomicity.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn publish_is_idempotent_and_reads_back() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let refs = env.objects("weights", 3);
    let m = manifest(ManifestKind::Checkpoint, vec![], refs.clone());

    let first = c.publish(env.store(), &m, Verification::Full, JOBS).await.unwrap();
    assert!(first.newly_published);
    assert_eq!(first.object_count, 3);
    let again = c.publish(env.store(), &m, Verification::Full, JOBS).await.unwrap();
    assert!(!again.newly_published);
    let stored = c.publish_stored(env.store(), m.digest, Verification::PresenceAndSize, JOBS).await.unwrap();
    assert!(!stored.newly_published);

    let back = c.manifest(&m.digest).await.unwrap().unwrap();
    assert_eq!(back.kind, ManifestKind::Checkpoint);
    assert!(back.parents.is_empty());
    let expected: Vec<(String, Digest)> = refs.iter().map(|r| (r.role.clone(), r.sha256)).collect();
    assert_eq!(back.objects, expected);
    assert!(c.manifest(&Digest::of(b"absent")).await.unwrap().is_none());

    let status = c.status().await.unwrap();
    let leaf_bytes: u64 = refs.iter().map(|r| r.bytes).sum();
    assert_eq!((status.objects, status.manifests, status.publications), (4, 1, 1));
    assert_eq!(status.object_bytes, leaf_bytes + m.bytes.len() as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_publishers_of_one_manifest_publish_once() {
    let env = env_or_skip!();
    let _ = env.catalog().await;
    let m = manifest(ManifestKind::Experiment, vec![], env.objects("run", 16));
    let tasks: Vec<_> = (0..8)
        .map(|_| {
            let (spec, store, m) = (env.spec(), env.store(), m.clone());
            tokio::spawn(async move {
                let mut c = Catalog::open(&spec).await.unwrap();
                c.publish(store, &m, Verification::Full, 2).await.unwrap()
            })
        })
        .collect();
    let mut newly = 0;
    for t in tasks {
        newly += usize::from(t.await.unwrap().newly_published);
    }
    assert_eq!(newly, 1);
    let status = env.catalog().await.status().await.unwrap();
    assert_eq!((status.objects, status.manifests, status.publications), (17, 1, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_publishers_with_overlapping_objects_do_not_deadlock() {
    let env = env_or_skip!();
    let _ = env.catalog().await;
    let shared = env.objects("shared", 64);
    let manifests: Vec<EncodedManifest> = (0..8)
        .map(|i| {
            let mut refs = shared.clone();
            refs.rotate_left(i * 7);
            if i % 2 == 1 {
                refs.reverse();
            }
            refs.push(env.put("own", format!("unique to manifest {i}").as_bytes()));
            manifest(ManifestKind::Tokens, vec![], refs)
        })
        .collect();
    let tasks: Vec<_> = manifests
        .iter()
        .cloned()
        .map(|m| {
            let (spec, store) = (env.spec(), env.store());
            tokio::spawn(async move {
                let mut c = Catalog::open(&spec).await.unwrap();
                tokio::time::timeout(Duration::from_secs(60), c.publish(store, &m, Verification::Full, 2))
                    .await
                    .expect("publication stalled")
                    .unwrap()
            })
        })
        .collect();
    for t in tasks {
        assert!(t.await.unwrap().newly_published);
    }
    let status = env.catalog().await.status().await.unwrap();
    assert_eq!((status.objects, status.manifests, status.publications), (64 + 8 + 8, 8, 8));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lineage_appends_preserve_snapshots_and_reject_cycles() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let base = env.objects("corpus", 2);
    let m1 = manifest(ManifestKind::Tokens, vec![], base.clone());
    c.publish(env.store(), &m1, Verification::Full, JOBS).await.unwrap();

    let mut grown = base.clone();
    grown.extend(env.objects("increment", 1));
    let m2 = manifest(ManifestKind::Tokens, vec![m1.digest], grown);
    c.publish(env.store(), &m2, Verification::Full, JOBS).await.unwrap();

    let old = c.manifest(&m1.digest).await.unwrap().unwrap();
    assert_eq!(old.objects.len(), 2, "an append must not change the old snapshot");
    assert!(old.parents.is_empty());
    let new = c.manifest(&m2.digest).await.unwrap().unwrap();
    assert_eq!((new.objects.len(), new.parents.clone()), (3, vec![m1.digest]));

    let orphan_parent = Digest::of(b"never published");
    let m3 = manifest(ManifestKind::Tokens, vec![orphan_parent], base);
    let e = c.publish(env.store(), &m3, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::UnknownParent(d) if d == orphan_parent), "{e}");

    let (h1, h2) = (m1.digest.to_hex(), m2.digest.to_hex());
    let e = CatalogError::from(
        c.client()
            .execute("INSERT INTO noetaryn.manifest_parent VALUES ($1, $2)", &[&h1, &h2])
            .await
            .unwrap_err(),
    );
    assert!(matches!(e, CatalogError::LineageCycle(_)), "{e}");
    let e = CatalogError::from(
        c.client()
            .execute("INSERT INTO noetaryn.manifest_parent VALUES ($1, $1)", &[&h1])
            .await
            .unwrap_err(),
    );
    // A self-loop is a cycle of length one; the trigger fires before the CHECK.
    assert!(matches!(e, CatalogError::LineageCycle(_)), "{e}");
    assert_eq!(c.status().await.unwrap().manifests, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_publication_leaves_only_orphans() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let good = env.objects("good", 2);

    // Missing object: never stored.
    let mut refs = good.clone();
    refs.push(ObjectRef { role: "ghost".into(), sha256: Digest::of(b"not stored"), bytes: 10 });
    let missing = manifest(ManifestKind::Dataset, vec![], refs);
    let e = c.publish(env.store(), &missing, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::MissingObject(_)), "{e}");

    // Wrong recorded size.
    let mut refs = good.clone();
    refs[0].bytes += 1;
    let wrong_size = manifest(ManifestKind::Checkpoint, vec![], refs);
    let e = c.publish(env.store(), &wrong_size, Verification::PresenceAndSize, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::SizeConflict { .. }), "{e}");

    // Silent corruption: caught by full verification and quarantined, so a
    // later presence-only check sees it as missing rather than trusting it.
    let victim = env.put("victim", b"0123456789abcdef");
    env.damage(&victim.sha256, b"0123456789abcdeX");
    let mut refs = good.clone();
    refs.push(victim.clone());
    let corrupt = manifest(ManifestKind::Checkpoint, vec![], refs);
    let e = c.publish(env.store(), &corrupt, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::CorruptObject(d) if d == victim.sha256), "{e}");
    let e = c.publish(env.store(), &corrupt, Verification::PresenceAndSize, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::MissingObject(d) if d == victim.sha256), "{e}");

    let status = c.status().await.unwrap();
    assert_eq!((status.objects, status.manifests, status.publications), (0, 0, 0), "no dangling catalog rows");
    let rec = c.reconcile(env.cas.clone(), Duration::ZERO).await.unwrap();
    // 2 good objects + 3 manifest documents stored before their transactions.
    assert_eq!(rec.orphans, 5, "{rec:?}");
    assert_eq!(rec.scanned, 5);
}
