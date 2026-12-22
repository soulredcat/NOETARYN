// SPDX-License-Identifier: Apache-2.0
//! Reviewed procedural storage, source access, revisions and native lookup.

use std::path::PathBuf;

use noetaryn_catalog::{MemoryApproval, ReviewStatus};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::procedure::{ProcedureRecord, PROCEDURE_FORMAT, PROCEDURAL_COMPONENT};
use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_cognition::semantic::{SemanticRecord, SEMANTIC_FORMAT, concept_identity};

use super::*;
use super::episodes::now_ms;

fn approval(status: ReviewStatus, seconds: u64) -> MemoryApproval {
    MemoryApproval { reviewer: "fixture owner".into(), evidence: "explicit generated procedure review".into(),
        status, retain_until_unix_ms: now_ms() + 1000 * seconds }
}

fn record(source: MemorySource, skill: &str) -> ProcedureRecord {
    ProcedureRecord { format: PROCEDURE_FORMAT.into(), format_version: 1, task: "fixture task".into(), skill: skill.into(),
        applicability: "generated nonempty inputs".into(), steps: vec!["Observe input".into(), "Apply fixture operation".into()],
        expected_result: "generated output".into(), observed_unix_ms: now_ms() - 10, sources: vec![source], supersedes: None }
}

fn write_record(env: &Env, name: &str, record: &ProcedureRecord) -> PathBuf {
    let path = env.dir.path().join(format!("{name}.json"));
    fs::write(&path, serde_json::to_vec_pretty(record).unwrap()).unwrap();
    path
}

fn query(task: &str) -> CognitiveMessage<'_> {
    CognitiveMessage::new(PROCEDURAL_COMPONENT, Representation::Concept { identity: concept_identity(task).unwrap() }).unwrap()
}

async fn dataset(env: &Env, c: &mut Catalog, body: &[u8]) -> (MemorySource, i64) {
    let object = env.put("text", body);
    c.register_object(env.store(), object.sha256).await.unwrap();
    let review = c.record_provenance(&provenance(object.sha256, RightsStatus::Approved)).await.unwrap();
    let source = manifest(ManifestKind::Dataset, vec![], vec![object.clone()]);
    c.publish(env.store(), &source, Verification::Full, JOBS).await.unwrap();
    (MemorySource { manifest: source.digest, object: object.sha256 }, review)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn procedure_registry_preserves_scope_lineage_and_retention() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, rights) = dataset(&env, &mut c, b"generated procedure evidence").await;
    let initial = record(source, "fixture algorithm");
    let review = approval(ReviewStatus::Supported, 60);
    let path = write_record(&env, "initial", &initial);
    let first = c.register_procedure(env.store(), path.clone(), review.clone(), JOBS).await.unwrap();
    let id = first.procedure.manifest;
    assert!(first.newly_published && first.procedure.active);
    assert_eq!(first.procedure.step_count, 2);
    assert_eq!(first.procedure.record, Digest::of(&initial.canonical_bytes().unwrap()));
    assert_eq!(c.read_procedure(env.store(), &id).await.unwrap(), initial.canonical_bytes().unwrap());
    assert!(!c.object_admitted(&first.procedure.record).await.unwrap());
    assert!(!c.manifest_admitted(&id).await.unwrap());
    let repeated = c.register_procedure(env.store(), path.clone(), review.clone(), JOBS).await.unwrap();
    assert!(!repeated.newly_published);
    assert_eq!(repeated.procedure, first.procedure);
    let changed = MemoryApproval { status: ReviewStatus::Disputed, ..review.clone() };
    assert!(c.register_procedure(env.store(), path, changed, JOBS).await.is_err());
    let bytes = initial.canonical_bytes().unwrap().len() as u64;
    let forged = Manifest::new(ManifestKind::Procedure, vec![source.manifest], vec![ObjectRef { role: "record.json".into(),
        sha256: first.procedure.record, bytes }], BTreeMap::from([("format".into(), "noetaryn.procedure/1".into())])).unwrap().encode().unwrap();
    assert!(matches!(c.publish(env.store(), &forged, Verification::Full, JOBS).await, Err(CatalogError::Procedure(_))));
    let false_dataset = manifest(ManifestKind::Dataset, vec![], vec![ObjectRef { role: "record.json".into(), sha256: first.procedure.record, bytes }]);
    assert!(matches!(c.publish(env.store(), &false_dataset, Verification::Full, JOBS).await, Err(CatalogError::RightsNotApproved { .. })));
    let mut wrong = initial.clone();
    wrong.sources[0].object = Digest::of(b"unregistered evidence");
    assert!(c.register_procedure(env.store(), write_record(&env, "wrong-source", &wrong), review.clone(), JOBS).await.is_err());
    let alternative = record(source, "competing algorithm");
    let competing = c.register_procedure(env.store(), write_record(&env, "alternative", &alternative), approval(ReviewStatus::Disputed, 60), JOBS).await.unwrap();
    let two = c.lookup_procedures(query("fixture task"), 10).await.unwrap();
    assert_eq!((two.scanned, two.procedures.len()), (2, 2));
    assert!(two.procedures.iter().any(|entry| entry.review_status == ReviewStatus::Disputed));
    let bounded = c.lookup_procedures(query("fixture task"), 1).await.unwrap();
    assert!(bounded.scan_limit_reached);
    assert_eq!(bounded.attempts, two.attempts[..1]);
    assert!(c.lookup_procedures(query("absent"), 10).await.unwrap().procedures.is_empty());
    assert!(c.lookup_procedures(query("fixture task"), 0).await.is_err());
    let misrouted = CognitiveMessage::new("semantic-memory", Representation::Concept { identity: first.procedure.task }).unwrap();
    assert!(c.lookup_procedures(misrouted, 10).await.is_err());
    let wrong_scope = ProcedureRecord { supersedes: Some(id), applicability: "different context".into(), ..initial.clone() };
    assert!(c.register_procedure(env.store(), write_record(&env, "wrong-scope", &wrong_scope), review.clone(), JOBS).await.is_err());
    let revision = ProcedureRecord { supersedes: Some(id), steps: vec!["Revised instruction".into()], ..initial.clone() };
    let revised = c.register_procedure(env.store(), write_record(&env, "revision", &revision), approval(ReviewStatus::Uncertain, 60), JOBS).await.unwrap();
    let old = c.procedure_info(&id).await.unwrap();
    assert_eq!(old.superseded_by, Some(revised.procedure.manifest));
    assert!(old.readable && !old.active);
    assert_eq!(c.read_procedure(env.store(), &id).await.unwrap(), initial.canonical_bytes().unwrap());
    let fork = ProcedureRecord { steps: vec!["Another revision".into()], ..revision.clone() };
    assert!(c.register_procedure(env.store(), write_record(&env, "fork", &fork), review.clone(), JOBS).await.is_err());
    let inventory = c.procedure_inventory(None, 20).await.unwrap();
    assert_eq!(inventory.len(), 3);
    let page = c.procedure_inventory(None, 1).await.unwrap();
    assert_eq!(page, inventory[..1]);
    assert_eq!(c.procedure_inventory(Some(page[0].manifest), 20).await.unwrap(), inventory[1..]);
    assert!(c.procedure_inventory(None, 0).await.is_err());
    let revised_id = revised.procedure.manifest;
    assert!(c.revoke_procedure(&revised_id, "fixture owner", "withdrawal").await.unwrap());
    assert!(!c.revoke_procedure(&revised_id, "fixture owner", "repeat withdrawal").await.unwrap());
    assert!(c.read_procedure(env.store(), &revised_id).await.is_err());
    assert_eq!(c.lookup_procedures(query("fixture task"), 10).await.unwrap().procedures, vec![competing.procedure.clone()]);
    c.decide_rights(rights, RightsStatus::Withdrawn, "withdraw source", "fixture owner").await.unwrap();
    let after = c.lookup_procedures(query("fixture task"), 10).await.unwrap();
    assert_eq!((after.scanned, after.inactive_sources, after.procedures.len()), (1, 1, 0));
    assert_eq!(after.attempts[0].manifest, competing.procedure.manifest);
    assert!(!after.attempts[0].active);
    let inaccessible = c.procedure_info(&id).await.unwrap();
    assert!(!inaccessible.readable && !inaccessible.sources_active);
    assert!(c.read_procedure(env.store(), &id).await.is_err());
    for sql in ["UPDATE noetaryn.procedure_record SET review_status='supported'", "DELETE FROM noetaryn.procedure_source", "TRUNCATE noetaryn.procedure_revocation"] {
        assert!(matches!(CatalogError::from(c.client().batch_execute(sql).await.unwrap_err()), CatalogError::AppendOnly(_)));
    }
    let target = env.dir.path().join("procedure-backup");
    backup::backup(&mut c, env.store(), &target, JOBS).await.unwrap();
    env.cluster.create_database("procedure_restore");
    let spec = env.spec().with_dbname("procedure_restore");
    let restored_root = env.dir.path().join("procedure-restore-cas");
    backup::restore(&target, &spec, &restored_root, JOBS).await.unwrap();
    let mut restored = Catalog::open(&spec).await.unwrap();
    assert_eq!(restored.procedure_info(&id).await.unwrap(), inaccessible);
    assert!(restored.procedure_info(&revised_id).await.unwrap().revoked);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upgrade_from_v4_preserves_semantic_records_and_procedure_revisions_cannot_fork() {
    let env = env_or_skip!();
    let mut c = Catalog::connect(&env.spec()).await.unwrap();
    for migration in &MIGRATIONS[..4] { c.client().batch_execute(migration.sql).await.unwrap(); }
    let (source, _) = dataset(&env, &mut c, b"existing reviewed source").await;
    let statement = SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1, subject: "fixture task".into(),
        relation: "fixture relation".into(), object: "fixture object".into(), context: "existing scope".into(),
        observed_unix_ms: now_ms()-10, valid_from_unix_ms: None, valid_until_unix_ms: None, sources: vec![source], supersedes: None };
    let path = env.dir.path().join("existing-claim.json");
    fs::write(&path, statement.canonical_bytes().unwrap()).unwrap();
    // A claim registered before schema 7 has no admission decision. The
    // decision table exists only while this claim is written and is dropped
    // before the upgrade, which leaves the rows a schema-4 catalog held.
    c.client().batch_execute("CREATE TABLE noetaryn.semantic_admission (claim_sha256 text, policy_sha256 text, verdict text, conflicts text[],
        object_masked text, object_values text)").await.unwrap();
    let review = approval(ReviewStatus::Supported, 60);
    let claim = c.register_semantic(env.store(), path.clone(), review.clone(), JOBS).await.unwrap().claim;
    c.client().batch_execute("DROP TABLE noetaryn.semantic_admission").await.unwrap();
    let before = c.status().await.unwrap();
    let migration = c.migrate().await.unwrap();
    assert_eq!((migration.before, migration.after, migration.applied), (4, 7, vec![5, 6, 7]));
    let after = c.status().await.unwrap();
    assert_eq!((before.objects, before.object_bytes, before.manifests, before.publications), (after.objects, after.object_bytes, after.manifests, after.publications));
    assert_eq!(c.semantic_info(&claim.manifest).await.unwrap(), claim);
    assert_eq!(c.read_semantic(env.store(), &claim.manifest).await.unwrap(), statement.canonical_bytes().unwrap());
    let repeated = c.register_semantic(env.store(), path, review, JOBS).await.unwrap();
    assert!(!repeated.newly_published && repeated.admission.is_none(), "an earlier claim keeps its recorded review");
    let forged = c.client().execute("INSERT INTO noetaryn.semantic_admission (claim_sha256,policy_sha256,verdict,conflicts)
        VALUES ($1,$2,'quarantined',ARRAY[$1])", &[&claim.manifest.to_hex(), &"0".repeat(64)]).await.unwrap_err();
    assert_eq!(forged.code().map(|state| state.code()), Some("NTA01"), "a quarantined claim must be disputed");

    let initial = record(source, "fixture algorithm");
    let review = approval(ReviewStatus::Supported, 60);
    let first = c.register_procedure(env.store(), write_record(&env, "initial", &initial), review.clone(), JOBS).await.unwrap();
    let id = first.procedure.manifest;
    let a = ProcedureRecord { supersedes: Some(id), steps: vec!["First revision".into()], ..initial.clone() };
    let b = ProcedureRecord { supersedes: Some(id), steps: vec!["Second revision".into()], ..initial };
    let mut other = Catalog::open(&env.spec()).await.unwrap();
    let (one, two) = tokio::join!(c.register_procedure(env.store(), write_record(&env, "a", &a), review.clone(), JOBS),
        other.register_procedure(env.store(), write_record(&env, "b", &b), review.clone(), JOBS));
    let winner = match (one, two) {
        (Ok(winner), Err(_)) | (Err(_), Ok(winner)) => winner,
        results => panic!("expected one accepted revision: {results:?}"),
    };
    assert_eq!(c.procedure_info(&id).await.unwrap().superseded_by, Some(winner.procedure.manifest));
    assert_eq!(c.lookup_procedures(query("fixture task"), 10).await.unwrap().procedures, vec![winner.procedure]);
    assert_eq!(c.procedure_inventory(None, 10).await.unwrap().len(), 2);
    assert!(c.verify_references(env.store(), Verification::Full, JOBS).await.unwrap().is_clean());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn expired_procedures_and_corrupt_sources_are_refused() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, _) = dataset(&env, &mut c, b"generated evidence").await;
    let initial = record(source, "expiring algorithm");
    let review = approval(ReviewStatus::Supported, 4);
    let receipt = c.register_procedure(env.store(), write_record(&env, "expiry", &initial), review.clone(), JOBS).await.unwrap();
    let wait = review.retain_until_unix_ms.saturating_sub(now_ms()) + 100;
    tokio::time::sleep(Duration::from_millis(wait)).await;
    assert!(!c.procedure_info(&receipt.procedure.manifest).await.unwrap().readable);
    assert!(c.read_procedure(env.store(), &receipt.procedure.manifest).await.is_err());
    assert!(c.lookup_procedures(query("fixture task"), 10).await.unwrap().attempts.is_empty());
    env.damage(&source.object, b"damaged evidence");
    let next = record(source, "new algorithm");
    let result = c.register_procedure(env.store(), write_record(&env, "corruption", &next), approval(ReviewStatus::Supported, 60), JOBS).await;
    assert!(matches!(result, Err(CatalogError::CorruptObject(_))));
    assert_eq!(c.procedure_inventory(None, 10).await.unwrap().len(), 1);
}
