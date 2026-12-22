// SPDX-License-Identifier: Apache-2.0
//! Versioned, idempotent, serialized migrations and upgrades.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn migrations_are_versioned_idempotent_and_serialized() {
    let env = env_or_skip!();
    let spec = env.spec();
    let err = Catalog::open(&spec).await.unwrap_err();
    assert!(matches!(err, CatalogError::SchemaOutdated { found: 0, required: 7 }), "{err}");

    let mut c = Catalog::connect(&spec).await.unwrap();
    let r = c.migrate().await.unwrap();
    assert_eq!((r.before, r.after, r.applied), (0, 7, vec![1, 2, 3, 4, 5, 6, 7]));
    let r = c.migrate().await.unwrap();
    assert_eq!((r.before, r.after), (7, 7));
    assert!(r.applied.is_empty());
    Catalog::open(&spec).await.unwrap();

    // Concurrent migrators: the advisory lock lets exactly one apply each step.
    env.cluster.create_database("race");
    let race = spec.with_dbname("race");
    let tasks: Vec<_> = (0..6)
        .map(|_| {
            let s = race.clone();
            tokio::spawn(async move { Catalog::connect(&s).await.unwrap().migrate().await.unwrap() })
        })
        .collect();
    let mut applied = Vec::new();
    for t in tasks {
        applied.extend(t.await.unwrap().applied);
    }
    applied.sort_unstable();
    assert_eq!(applied, vec![1, 2, 3, 4, 5, 6, 7]);

    // A database migrated by a newer binary is refused, not downgraded.
    let mut newer = Catalog::connect(&race).await.unwrap();
    newer.client().execute("INSERT INTO noetaryn.schema_migration(version) VALUES (8)", &[]).await.unwrap();
    assert!(matches!(Catalog::open(&race).await.unwrap_err(), CatalogError::SchemaTooNew { database: 8, supported: 7 }));
    assert!(matches!(newer.migrate().await.unwrap_err(), CatalogError::SchemaTooNew { .. }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upgrade_from_v1_keeps_data_and_enforces_append_only() {
    let env = env_or_skip!();
    let mut c = Catalog::connect(&env.spec()).await.unwrap();
    c.client().batch_execute(MIGRATIONS[0].sql).await.unwrap();
    let sha = Digest::of(b"v1 object").to_hex();
    c.client()
        .execute("INSERT INTO noetaryn.object(sha256, logical_bytes) VALUES ($1, 9)", &[&sha])
        .await
        .unwrap();
    // v1 left immutability to the application.
    c.client().execute("UPDATE noetaryn.object SET logical_bytes = 9", &[]).await.unwrap();

    let r = c.migrate().await.unwrap();
    assert_eq!((r.before, r.after, r.applied), (1, 7, vec![2, 3, 4, 5, 6, 7]));
    let status = c.status().await.unwrap();
    assert_eq!((status.objects, status.object_bytes), (1, 9));

    for sql in [
        "UPDATE noetaryn.object SET logical_bytes = 10",
        "DELETE FROM noetaryn.object",
        "TRUNCATE noetaryn.object CASCADE",
        "DELETE FROM noetaryn.schema_migration",
        "UPDATE noetaryn.schema_migration SET version = 7",
    ] {
        let e = CatalogError::from(c.client().batch_execute(sql).await.unwrap_err());
        assert!(matches!(e, CatalogError::AppendOnly(_)), "{sql}: {e}");
    }
    assert_eq!(c.status().await.unwrap().objects, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upgrade_from_v2_preserves_published_manifests_and_rights() {
    let env = env_or_skip!();
    let mut c = Catalog::connect(&env.spec()).await.unwrap();
    for migration in &MIGRATIONS[..2] {
        c.client().batch_execute(migration.sql).await.unwrap();
    }
    let source = env.put("text", b"existing v2 dataset");
    c.register_object(env.store(), source.sha256).await.unwrap();
    c.record_provenance(&provenance(source.sha256, RightsStatus::Approved)).await.unwrap();
    let m = manifest(ManifestKind::Dataset, vec![], vec![source]);
    c.publish(env.store(), &m, Verification::Full, JOBS).await.unwrap();
    assert!(c.manifest_admitted(&m.digest).await.unwrap());
    let before = c.status().await.unwrap();
    let report = c.migrate().await.unwrap();
    assert_eq!((report.before, report.after, report.applied), (2, 7, vec![3, 4, 5, 6, 7]));
    let after = c.status().await.unwrap();
    assert_eq!((after.objects, after.object_bytes, after.manifests), (before.objects, before.object_bytes, before.manifests));
    assert!(c.manifest_admitted(&m.digest).await.unwrap());
    assert!(c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap().is_clean());
}
