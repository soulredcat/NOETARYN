// SPDX-License-Identifier: Apache-2.0
//! Rights gating, reference verification and reconciliation.

use super::*;
use noetaryn_store::Encoding;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dataset_publication_requires_approved_rights() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let refs = env.objects("text", 2);
    let (a, b) = (refs[0].sha256, refs[1].sha256);
    let dataset = manifest(ManifestKind::Dataset, vec![], refs.clone());

    let e = c.publish(env.store(), &dataset, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::RightsNotApproved { count: 2, .. }), "{e}");

    // Provenance needs a cataloged, verified object.
    let e = c.record_provenance(&provenance(a, RightsStatus::Approved)).await.unwrap_err();
    assert!(matches!(&e, CatalogError::Db { code: Some(code), .. } if code == "23503"), "{e}");
    assert_eq!(c.register_object(env.store(), a).await.unwrap(), refs[0].bytes);
    c.register_object(env.store(), b).await.unwrap();
    let pa = c.record_provenance(&provenance(a, RightsStatus::Approved)).await.unwrap();
    let pb = c.record_provenance(&provenance(b, RightsStatus::Quarantine)).await.unwrap();

    let e = c.publish(env.store(), &dataset, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::RightsNotApproved { count: 1, first } if first == b), "{e}");
    c.decide_rights(pb, RightsStatus::Approved, "license reviewed", "owner").await.unwrap();
    assert!(c.publish(env.store(), &dataset, Verification::Full, JOBS).await.unwrap().newly_published);

    // Withdrawal blocks new datasets but never rewrites history.
    c.decide_rights(pa, RightsStatus::Withdrawn, "source withdrew consent", "owner").await.unwrap();
    assert!(!c.object_admitted(&a).await.unwrap());
    assert!(c.object_admitted(&b).await.unwrap());
    let reuse = manifest(ManifestKind::Dataset, vec![dataset.digest], refs[..1].to_vec());
    let e = c.publish(env.store(), &reuse, Verification::Full, JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::RightsNotApproved { count: 1, first } if first == a), "{e}");
    assert!(c.manifest(&dataset.digest).await.unwrap().is_some());
    let e = CatalogError::from(c.client().batch_execute("DELETE FROM noetaryn.rights_decision").await.unwrap_err());
    assert!(matches!(e, CatalogError::AppendOnly(_)), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verify_references_finds_missing_truncated_and_corrupt_objects() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let refs = env.objects("blob", 4);
    let m = manifest(ManifestKind::Evaluation, vec![], refs.clone());
    c.publish(env.store(), &m, Verification::PresenceAndSize, JOBS).await.unwrap();

    let clean = c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap();
    assert!(clean.is_clean(), "{clean:?}");
    assert_eq!(clean.checked, 5);

    fs::remove_file(env.cas.object_path(&refs[1].sha256)).unwrap();
    let truncated = vec![b'x'; (refs[2].bytes - 1) as usize];
    env.damage(&refs[2].sha256, &truncated);
    let mut flipped = vec![b'y'; refs[3].bytes as usize];
    flipped[0] = b'z';
    env.damage(&refs[3].sha256, &flipped);

    let quick = c.verify_references(env.store(), Verification::PresenceAndSize, JOBS).await.unwrap();
    assert_eq!((quick.checked, quick.missing, quick.size_mismatch, quick.corrupt), (5, 1, 1, 0), "{quick:?}");
    let full = c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap();
    assert_eq!((full.missing, full.corrupt, full.size_mismatch), (1, 2, 0), "{full:?}");
    assert_eq!(full.samples.len(), 3);
    let after = c.verify_references(env.store(), Verification::PresenceAndSize, JOBS).await.unwrap();
    assert_eq!(after.missing, 3, "corrupt objects were quarantined: {after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reconcile_reports_orphans_without_deleting() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let m = manifest(ManifestKind::Tokenizer, vec![], env.objects("vocab", 1));
    c.publish(env.store(), &m, Verification::Full, JOBS).await.unwrap();
    let orphan = env.put("orphan", b"written but never published");

    let now = c.reconcile(env.cas.clone(), Duration::ZERO).await.unwrap();
    assert_eq!((now.scanned, now.orphans, now.recent_unreferenced), (3, 1, 0), "{now:?}");
    assert_eq!(now.orphan_bytes, orphan.bytes);
    assert_eq!(now.samples, vec![orphan.sha256.to_hex()]);
    let graced = c.reconcile(env.cas.clone(), Duration::from_secs(3600)).await.unwrap();
    assert_eq!((graced.orphans, graced.recent_unreferenced), (0, 1), "{graced:?}");
    assert_eq!(env.cas.size(&orphan.sha256).unwrap(), Some(orphan.bytes), "reconcile never deletes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verify_and_backup_detect_missing_cataloged_representation() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let text = b"mixed encoding".repeat(1000);
    let compressed = env.cas.put_encoded(&mut &text[..], Encoding::Zstd).unwrap();
    env.cas.put_bytes(&text).unwrap();
    let m = manifest(ManifestKind::Evaluation, vec![], vec![ObjectRef {
        role: "document".into(), sha256: compressed.digest, bytes: compressed.bytes,
    }]);
    c.publish(env.store(), &m, Verification::Full, JOBS).await.unwrap();
    assert!(c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap().is_clean());
    fs::remove_file(env.cas.copy_path(&compressed.digest, Encoding::Zstd)).unwrap();
    assert_eq!(env.cas.read_small(&compressed.digest, compressed.bytes).unwrap(), text);
    let report = c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap();
    assert_eq!(report.corrupt, 1);
    assert!(!report.is_clean());
    assert!(backup::backup(&mut c, env.store(), &env.dir.path().join("incomplete"), JOBS).await.is_err());
}
