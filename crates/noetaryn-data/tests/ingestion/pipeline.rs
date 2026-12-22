// SPDX-License-Identifier: Apache-2.0
//! Ingestion through the admission engine: review binding, budgets,
//! restart and thread-count determinism, the decision ledger and the
//! admission lineage of the published pool.

use std::fs;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, RightsStatus, Verification};
use noetaryn_data::{ingest, stage};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use serde_json::{json, Value};

use crate::fixture::{approve, fixture, leaves, manifest, plan, reference, retained};

#[tokio::test]
async fn full_pipeline_is_repeatable_and_requires_current_review() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = fixture(dir.path());
    let (reference, reference_rights) = reference(&mut db, &cas, &retained()).await;

    let mut invalid = v.clone();
    invalid["sources"][0]["license"] = json!("unknown");
    assert!(stage(&mut db, cas.clone(), &plan(&invalid)).await.is_err());
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    assert_eq!(staged, stage(&mut db, cas.clone(), &plan(&v)).await.unwrap());
    let manifests = db.status().await.unwrap().manifests;
    assert!(ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.is_err());
    assert_eq!(db.status().await.unwrap().manifests, manifests, "nothing is published without review");
    let first = approve(&mut db, &staged).await;
    let mut altered = v.clone();
    altered["sources"][0]["attribution"] = json!("a different attribution");
    assert!(ingest(&mut db, cas.clone(), plan(&altered), reference, 1).await.is_err());
    for key in ["max_decoded_bytes", "max_records"] {
        let mut small = v.clone();
        small[key] = json!(1);
        assert!(ingest(&mut db, cas.clone(), plan(&small), reference, 1).await.is_err());
    }
    let pool = manifest(&cas, &reference).parent_digests[0];
    assert!(ingest(&mut db, cas.clone(), plan(&v), pool, 1).await.is_err(), "not a reference manifest");
    // Raw parents are durable even when normalization fails. Resume from
    // CAS with the original input file gone.
    fs::remove_file(dir.path().join("wiki")).unwrap();
    let result = ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.unwrap();
    assert!(db.status().await.unwrap().manifests > manifests);
    let audit = &result["audit"];
    assert_eq!((&audit["seen"], &audit["retained"], &audit["quarantined"], &audit["rejected"]), (&json!(10), &json!(3), &json!(0), &json!(7)));
    assert_eq!(audit["reasons"]["exact"], 2);
    assert_eq!((&audit["reasons"]["near"], &audit["reasons"]["namespace"], &audit["reasons"]["message_policy"]), (&json!(1), &json!(1), &json!(2)));
    assert!(audit["reasons"]["coverage"].as_u64().unwrap() >= 1, "the French record is refused: {audit}");
    assert_eq!((&result["policy"], &result["reference"]), (&json!("uka-1"), &json!(reference)));

    let digest: Digest = serde_json::from_value(result["manifest"].clone()).unwrap();
    let root = manifest(&cas, &digest);
    assert_eq!(root.parent_digests.len(), 5);
    assert!(root.parent_digests.contains(&reference));
    assert_eq!(root.parent_digests, db.manifest(&digest).await.unwrap().unwrap().parents);
    assert_eq!((root.attributes["split"].as_str(), root.attributes["admission.policy"].as_str()), ("unsplit", "uka-1"));
    assert_eq!(root.attributes["admission.reference"], reference.to_hex());
    assert_eq!(json!(root.attributes["admission.policy_sha256"]), result["policy_sha256"]);
    let mut decisions = vec![];
    for r in leaves(&cas, &digest) {
        let bytes = cas.read_small(&r.sha256, 8 << 20).unwrap();
        let contents = std::str::from_utf8(&bytes).unwrap();
        assert!(!contents.contains("Excluded text.") && !contents.contains("capitale"), "no refused text in any leaf");
        match r.role.as_str() {
            "articles" => assert!(contents.contains("The ocean")),
            "dialogues" => assert!(contents.contains("\"role\":\"assistant\"")),
            role => {
                assert_eq!(role, "decisions");
                decisions.extend(contents.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()));
            }
        }
    }
    assert_eq!(decisions.len(), 10, "every unit has a decision");
    let approved: Vec<_> = decisions.iter().filter(|d| d["verdict"] == "APPROVED").collect();
    assert_eq!(approved.len(), 3);
    assert!(approved.iter().all(|d| d["signals"]["coverage"].as_f64() == Some(1.0) && d["reasons"] == json!([])));
    let duplicates = decisions.iter().filter(|d| d["duplicate_of"].is_string()).count();
    assert_eq!(duplicates, 3);

    let before = db.status().await.unwrap();
    let again = ingest(&mut db, cas.clone(), plan(&v), reference, available_jobs()).await.unwrap();
    assert_eq!((&again["manifest"], &again["newly_published"]), (&result["manifest"], &json!(false)));
    assert_eq!(before, db.status().await.unwrap());
    assert!(db.verify_references(cas.clone(), Verification::Full, 2).await.unwrap().is_clean());
    // The reference's lineage binds ingestion as the sources' does.
    db.decide_rights(reference_rights[0], RightsStatus::Withdrawn, "withdrawn", "fixture").await.unwrap();
    assert!(ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.is_err());
    db.decide_rights(reference_rights[0], RightsStatus::Approved, "reviewed again", "fixture").await.unwrap();
    db.decide_rights(first, RightsStatus::Withdrawn, "withdrawn", "fixture").await.unwrap();
    assert!(ingest(&mut db, cas, plan(&v), reference, 1).await.is_err());
}

#[tokio::test]
async fn refuses_replaced_files_and_corrupt_cas_input() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = fixture(dir.path());
    let (reference, _) = reference(&mut db, &cas, &retained()).await;
    let manifests = db.status().await.unwrap().manifests;
    let path = dir.path().join("wiki");
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(stage(&mut db, cas.clone(), &plan(&v)).await.is_err());
    bytes[0] ^= 1;
    fs::write(&path, &bytes).unwrap();
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    approve(&mut db, &staged).await;
    let object = cas.object_path(&Digest::of(&bytes));
    fs::remove_file(&object).unwrap();
    fs::write(object, vec![0; bytes.len()]).unwrap();
    assert!(ingest(&mut db, cas, plan(&v), reference, 1).await.is_err());
    assert_eq!(db.status().await.unwrap().manifests, manifests);
}
