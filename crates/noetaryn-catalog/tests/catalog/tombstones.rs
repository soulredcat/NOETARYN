// SPDX-License-Identifier: Apache-2.0
//! Tombstones for legal deletion: rights basis, erasure, refusal of
//! re-ingest, interrupted erasures, backups, restores and the v5 upgrade.

use super::*;

/// Registers `data` with approved provenance; returns its reference and
/// provenance record id.
async fn approved(env: &Env, c: &mut Catalog, role: &str, data: &[u8]) -> (ObjectRef, i64) {
    let r = env.put(role, data);
    c.register_object(env.store(), r.sha256).await.unwrap();
    let id = c.record_provenance(&provenance(r.sha256, RightsStatus::Approved)).await.unwrap();
    (r, id)
}

async fn withdraw(c: &mut Catalog, id: i64) {
    c.decide_rights(id, RightsStatus::Withdrawn, "source withdrew its licence", "fixture owner").await.unwrap();
}

fn tombstoned(e: &CatalogError) -> bool {
    matches!(e, CatalogError::Tombstoned(_))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tombstones_rest_on_withdrawal_erase_every_copy_and_refuse_reingest() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let text = b"a document whose licence was withdrawn ".repeat(4096);
    let zstd = env.cas.put_encoded(&mut &text[..], Encoding::Zstd).unwrap();
    let (doc, id) = approved(&env, &mut c, "doc", &text).await;
    assert_eq!((doc.sha256, env.cas.representations(&doc.sha256).unwrap().len()), (zstd.digest, 2));
    let (other, _) = approved(&env, &mut c, "doc", b"a document that stays").await;
    let data = manifest(ManifestKind::Dataset, vec![], vec![doc.clone(), other.clone()]);
    c.publish(env.store(), &data, Verification::Full, JOBS).await.unwrap();
    assert!(c.manifest_admitted(&data.digest).await.unwrap());

    let unknown = Digest::of(b"never cataloged");
    for refused in [doc.sha256, unknown] {
        let e = c.tombstone(env.store(), &[refused], "takedown", "fixture owner", JOBS).await.unwrap_err();
        assert!(matches!(e, CatalogError::TombstoneRefused(_)), "{e}");
    }
    assert!(env.cas.read_small(&doc.sha256, u64::MAX).is_ok(), "a refused tombstone erases nothing");

    withdraw(&mut c, id).await;
    let report = c.tombstone(env.store(), &[doc.sha256, doc.sha256], "takedown notice 17", "fixture owner", JOBS).await.unwrap();
    assert_eq!(report, TombstoneReport { recorded: 1, already_recorded: 0, files_erased: 2 });
    assert!(matches!(env.cas.read_small(&doc.sha256, u64::MAX), Err(CasError::Erased(_))));
    assert!(!c.object_admitted(&doc.sha256).await.unwrap());
    assert!(!c.manifest_admitted(&data.digest).await.unwrap());
    let again = c.tombstone(env.store(), &[doc.sha256], "repeat", "fixture owner", JOBS).await.unwrap();
    assert_eq!(again, TombstoneReport { recorded: 0, already_recorded: 1, files_erased: 0 });

    // The manifest and its history stay; integrity knows the copies must be gone.
    assert!(c.manifest(&data.digest).await.unwrap().is_some());
    let integrity = c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap();
    assert!(integrity.is_clean() && integrity.tombstoned == 1, "{integrity:?}");

    // Re-ingest is refused by the store, and the catalog refuses every new
    // record: manifest entries, provenance and rights decisions.
    assert!(matches!(env.cas.put_bytes(&text), Err(CasError::Erased(_))));
    let elsewhere = tempfile::tempdir().unwrap();
    let fresh: Arc<dyn ObjectStore> = Arc::new(LocalCas::init(elsewhere.path(), CasOptions::default()).unwrap());
    fresh.put_bytes(&text).unwrap();
    let again = manifest(ManifestKind::Checkpoint, vec![], vec![doc.clone()]);
    assert!(tombstoned(&c.publish(fresh.clone(), &again, Verification::Full, JOBS).await.unwrap_err()));
    let e = c.record_provenance(&provenance(doc.sha256, RightsStatus::Approved)).await.unwrap_err();
    assert!(tombstoned(&e), "{e}");
    let e = c.decide_rights(id, RightsStatus::Approved, "reconsidered", "fixture owner").await.unwrap_err();
    assert!(tombstoned(&e), "{e}");
    c.decide_rights(id, RightsStatus::Rejected, "still refused", "fixture owner").await.unwrap();
    let hex = doc.sha256.to_hex();
    let e = CatalogError::from(c.client().execute("DELETE FROM noetaryn.tombstone WHERE sha256 = $1", &[&hex]).await.unwrap_err());
    assert!(matches!(e, CatalogError::AppendOnly(_)), "{e}");
    assert!(c.object_admitted(&other.sha256).await.unwrap(), "other objects are unaffected");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reconciliation_finishes_an_interrupted_erasure() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (doc, id) = approved(&env, &mut c, "doc", b"erasure interrupted after its decision committed").await;
    withdraw(&mut c, id).await;
    // The decision committed, then the process stopped before erasing.
    let hex = doc.sha256.to_hex();
    c.client()
        .execute("INSERT INTO noetaryn.tombstone (sha256, provenance_id, decided_by, reason) VALUES ($1, $2, 'fixture owner', 'takedown')", &[&hex, &id])
        .await
        .unwrap();
    let integrity = c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap();
    assert!(!integrity.is_clean() && integrity.tombstoned_present == 1, "{integrity:?}");

    let report = c.reconcile(env.cas.clone(), Duration::ZERO).await.unwrap();
    assert_eq!((report.tombstoned_erased, report.orphans), (1, 0), "{report:?}");
    assert!(matches!(env.cas.open(&doc.sha256), Err(CasError::Erased(_))));
    assert!(c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap().is_clean());
    assert_eq!(c.reconcile(env.cas.clone(), Duration::ZERO).await.unwrap().tombstoned_erased, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn backups_skip_tombstones_and_carry_later_erasures_into_restores() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (early, early_id) = approved(&env, &mut c, "doc", b"withdrawn before the backup").await;
    let (late, late_id) = approved(&env, &mut c, "doc", b"withdrawn after the backup").await;
    let (kept, _) = approved(&env, &mut c, "doc", b"never withdrawn").await;
    let data = manifest(ManifestKind::Dataset, vec![], vec![early.clone(), late.clone(), kept.clone()]);
    c.publish(env.store(), &data, Verification::Full, JOBS).await.unwrap();
    withdraw(&mut c, early_id).await;
    c.tombstone(env.store(), &[early.sha256], "takedown 1", "fixture owner", JOBS).await.unwrap();

    let status = c.status().await.unwrap();
    let out = env.dir.path().join("backup");
    let made = backup::backup(&mut c, env.store(), &out, JOBS).await.unwrap();
    assert_eq!((made.object_count, made.object_bytes), (status.objects - 1, status.object_bytes - early.bytes));
    let held = LocalCas::open(out.join("cas"), CasOptions::default()).unwrap();
    assert!(matches!(held.open(&early.sha256), Err(CasError::NotFound(_))), "tombstoned bytes are never backed up");
    drop(held);

    withdraw(&mut c, late_id).await;
    c.tombstone(env.store(), &[late.sha256], "takedown 2", "fixture owner", JOBS).await.unwrap();
    let propagated = backup::propagate_erasures(&mut c, &out, JOBS).await.unwrap();
    assert_eq!((propagated.erasures, propagated.files_erased), (2, 1));
    let again = backup::propagate_erasures(&mut c, &out, JOBS).await.unwrap();
    assert_eq!((again.erasures, again.files_erased), (2, 0));
    let held = LocalCas::open(out.join("cas"), CasOptions::default()).unwrap();
    assert!(matches!(held.open(&late.sha256), Err(CasError::Erased(_))));
    assert!(held.open(&kept.sha256).is_ok());
    drop(held);

    env.cluster.create_database("restored");
    let target = env.cluster.spec("restored");
    let root = env.dir.path().join("restored-cas");
    let report = backup::restore(&out, &target, &root, JOBS).await.unwrap();
    assert_eq!(report.erasures_applied, 1, "the dump already held the first tombstone");
    assert_eq!((report.objects, report.object_bytes), (made.object_count - 1, made.object_bytes - late.bytes));
    let mut r = Catalog::open(&target).await.unwrap();
    let restored: Arc<dyn ObjectStore> = Arc::new(LocalCas::open(&root, CasOptions::default()).unwrap());
    for gone in [&early, &late] {
        assert!(!r.object_admitted(&gone.sha256).await.unwrap());
        assert!(matches!(restored.open(&gone.sha256), Err(CasError::NotFound(_))));
        assert!(tombstoned(&r.record_provenance(&provenance(gone.sha256, RightsStatus::Approved)).await.unwrap_err()));
    }
    assert!(r.object_admitted(&kept.sha256).await.unwrap());
    let integrity = r.verify_references(restored, Verification::Full, JOBS).await.unwrap();
    assert!(integrity.is_clean() && integrity.tombstoned == 2, "{integrity:?}");
    let decided: String = r
        .client()
        .query_one("SELECT reason FROM noetaryn.tombstone WHERE sha256 = $1", &[&late.sha256.to_hex()])
        .await
        .unwrap()
        .get(0);
    assert_eq!(decided, "takedown 2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upgrade_from_v5_keeps_rights_and_adds_tombstones() {
    let env = env_or_skip!();
    let mut c = Catalog::connect(&env.spec()).await.unwrap();
    for migration in &MIGRATIONS[..5] {
        c.client().batch_execute(migration.sql).await.unwrap();
    }
    let doc = env.put("doc", b"recorded before tombstones existed");
    c.register_object(env.store(), doc.sha256).await.unwrap();
    let id = c.record_provenance(&provenance(doc.sha256, RightsStatus::Approved)).await.unwrap();
    let r = c.migrate().await.unwrap();
    assert_eq!((r.before, r.after, r.applied), (5, 7, vec![6, 7]));
    assert!(c.object_admitted(&doc.sha256).await.unwrap());
    let e = c.tombstone(env.store(), &[doc.sha256], "takedown", "fixture owner", JOBS).await.unwrap_err();
    assert!(matches!(e, CatalogError::TombstoneRefused(_)), "{e}");
    withdraw(&mut c, id).await;
    let report = c.tombstone(env.store(), &[doc.sha256], "takedown", "fixture owner", JOBS).await.unwrap();
    assert_eq!((report.recorded, report.files_erased), (1, 1));
}
