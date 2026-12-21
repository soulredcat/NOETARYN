// SPDX-License-Identifier: Apache-2.0
//! Independent native graph scans, reference path audit and signed outcomes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, ReviewStatus, RightsStatus, SemanticApproval, SemanticInfo, Verification};
use noetaryn_cognition::semantic::{concept_identity, SemanticRecord, SemanticSource, SEMANTIC_FORMAT};
use noetaryn_eval::memory::{evaluate_semantic_memory, SemanticMemoryExam, SemanticMemoryProtocol, SemanticQuery, SemanticQueryClass};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use serde_json::Value;

const EVALUATOR: &str = env!("CARGO_BIN_EXE_noetaryn-evaluator");

fn private_dir(path: &Path) {
    fs::create_dir(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn private_file(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

fn private_json(path: &Path, value: &impl serde::Serialize) {
    private_file(path, &serde_json::to_vec(value).unwrap());
}

fn command(state: &Path, args: &[&str]) -> Output {
    Command::new(EVALUATOR).env("NOETARYN_EVAL_STATE", state).args(args).output().unwrap()
}

fn success(state: &Path, args: &[&str]) -> Vec<u8> {
    let out = command(state, args);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

async fn dataset(catalog: &mut Catalog, store: Arc<LocalCas>, body: &[u8]) -> (SemanticSource, i64) {
    let object = store.put_bytes(body).unwrap();
    catalog.register_object(store.clone(), object.digest).await.unwrap();
    let provenance = catalog.record_provenance(&ProvenanceRecord {
        object: object.digest, source_id: format!("generated-fixture:{}", object.digest),
        acquired_at: SystemTime::now(), rights_status: RightsStatus::Approved,
        rights_evidence: "independent generated fixture permission".into(), transform_version: "fixture/1".into(),
        reviewer: Some("fixture examiner".into()),
    }).await.unwrap();
    let manifest = Manifest::new(ManifestKind::Dataset, vec![], vec![ObjectRef {
        role: "text".into(), sha256: object.digest, bytes: object.bytes,
    }], BTreeMap::new()).unwrap().encode().unwrap();
    catalog.publish(store, &manifest, Verification::Full, 2).await.unwrap();
    (SemanticSource { manifest: manifest.digest, object: object.digest }, provenance)
}

fn observation(source: SemanticSource, now: u64, from: &str, to: &str) -> SemanticRecord {
    SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1,
        subject: from.into(), relation: "fixture relationship".into(), object: to.into(),
        context: "private reviewed fixture".into(), observed_unix_ms: now - 10,
        valid_from_unix_ms: None, valid_until_unix_ms: None, sources: vec![source], supersedes: None }
}

async fn admit(catalog: &mut Catalog, store: Arc<LocalCas>, path: &Path, record: &SemanticRecord,
               status: ReviewStatus, deadline: u64) -> SemanticInfo {
    private_file(path, &record.canonical_bytes().unwrap());
    catalog.register_semantic(store, path.to_path_buf(), SemanticApproval {
        reviewer: "fixture examiner".into(), evidence: "explicit generated review".into(),
        status, retain_until_unix_ms: deadline,
    }, 2).await.unwrap().claim
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn independent_semantic_memory_audits_paths_and_preserves_review_states() {
    let Some(cluster) = TestCluster::start() else { return; };
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"]);
    for dir in ["semantic-memory-protocols", "semantic-memory-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "semantic-fixture";
    let private_catalog = state.join("catalog-memory-catalogs").join(name);
    private_dir(&private_catalog);
    let cas_root = private_catalog.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    catalog.migrate().await.unwrap();
    catalog.client().batch_execute("CREATE ROLE semantic_examiner LOGIN;
        GRANT USAGE ON SCHEMA noetaryn TO semantic_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO semantic_examiner;").await.unwrap();
    let connection = cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=semantic_examiner");
    private_file(&private_catalog.join("connection"), connection.as_bytes());
    let (source, rights) = dataset(&mut catalog, store.clone(), b"generated reviewed graph source").await;
    let (withdrawn, withdrawn_rights) = dataset(&mut catalog, store.clone(), b"generated source to withdraw").await;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let deadline = now + 600_000;
    let path = state.join("fixture-record.json");
    let old = admit(&mut catalog, store.clone(), &path, &observation(source, now, "direct root", "obsolete"),
        ReviewStatus::Supported, deadline).await;
    let mut revision = observation(source, now, "direct root", "direct target");
    revision.supersedes = Some(old.manifest);
    let current = admit(&mut catalog, store.clone(), &path, &revision, ReviewStatus::Uncertain, deadline).await;
    let competing = admit(&mut catalog, store.clone(), &path, &observation(source, now, "direct root", "competing target"),
        ReviewStatus::Disputed, deadline).await;
    let mut graph = BTreeMap::new();
    for (from, to, backing, status) in [
        ("alpha", "beta", source, ReviewStatus::Supported),
        ("alpha", "gamma", source, ReviewStatus::Supported),
        ("beta", "delta", source, ReviewStatus::Uncertain),
        ("gamma", "delta", source, ReviewStatus::Disputed),
        ("beta", "gamma", source, ReviewStatus::Supported),
        ("beta", "beta", source, ReviewStatus::Supported),
        ("delta", "epsilon", source, ReviewStatus::Supported),
        ("delta", "blocked", withdrawn, ReviewStatus::Supported),
        ("blocked", "unreachable", source, ReviewStatus::Supported),
        ("isolated", "hidden", withdrawn, ReviewStatus::Supported),
    ] {
        let claim = admit(&mut catalog, store.clone(), &path, &observation(backing, now, from, to), status, deadline).await;
        graph.insert((from, to), claim.manifest);
    }
    catalog.decide_rights(withdrawn_rights, RightsStatus::Withdrawn, "fixture source withdrawal", "fixture examiner").await.unwrap();
    let claims = catalog.semantic_inventory(None, 100).await.unwrap();
    assert_eq!(claims.len(), 13);
    let id = |label| concept_identity(label).unwrap();
    let exam = SemanticMemoryExam { format: "noetaryn.semantic-memory-exam".into(), format_version: 1, claims,
        queries: vec![
            SemanticQuery { class: SemanticQueryClass::Direct, root: id("direct root"),
                relevant_concepts: BTreeSet::from([id("direct target"), id("competing target")]),
                relevant_claims: BTreeSet::from([current.manifest, competing.manifest]) },
            SemanticQuery { class: SemanticQueryClass::Multihop, root: id("alpha"),
                relevant_concepts: BTreeSet::from([id("delta"), id("epsilon")]),
                relevant_claims: BTreeSet::from([graph[&("alpha", "beta")], graph[&("beta", "delta")], graph[&("delta", "epsilon")]]) },
            SemanticQuery { class: SemanticQueryClass::Absent, root: id("isolated"),
                relevant_concepts: BTreeSet::new(), relevant_claims: BTreeSet::new() },
        ] };
    let protocol = SemanticMemoryProtocol { format: "noetaryn.semantic-memory-protocol".into(), format_version: 1,
        name: name.into(), evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 20, depth_limit: 3,
        max_total_scanned_claims: 120, max_verified_bytes: 1 << 20, minimum_queries_per_class: 1,
        minimum_direct_recall: 1.0, minimum_multihop_recall: 1.0, minimum_claim_recall: 1.0,
        maximum_absent_hit_rate: 0.0, minimum_multihop_gain: 1.0 };
    let mut invalid = exam.clone();
    invalid.queries[0].relevant_claims.insert(old.manifest);
    assert!(invalid.validate(&protocol).is_err());
    let mut invalid = exam.clone();
    invalid.queries[1].relevant_concepts.insert(id("unreachable"));
    assert!(invalid.validate(&protocol).is_err());
    let mut invalid = exam.clone();
    invalid.claims.retain(|entry| entry.manifest != graph[&("blocked", "unreachable")]);
    assert!(evaluate_semantic_memory(&mut catalog, store.clone(), &protocol, &invalid).await.is_err());
    let limited = SemanticMemoryProtocol { scan_limit: 1, max_total_scanned_claims: 6, ..protocol.clone() };
    let limited_score = evaluate_semantic_memory(&mut catalog, store.clone(), &limited, &exam).await.unwrap();
    assert!(!limited_score.accepted);
    let limited_score = serde_json::to_value(limited_score).unwrap();
    assert_eq!(limited_score["association"]["classes"]["multihop"]["concepts"]["mean_recall"], 0.0);
    let low_budget = SemanticMemoryProtocol { max_verified_bytes: 1, ..protocol.clone() };
    assert!(evaluate_semantic_memory(&mut catalog, store.clone(), &low_budget, &exam).await.is_err());
    assert!(exam.validate(&SemanticMemoryProtocol { max_total_scanned_claims: 119, ..protocol.clone() }).is_err());

    let declare = ["declare-semantic-memory", "--protocol", name];
    let score = ["score-semantic-memory", "--protocol", name];
    assert!(!command(state, &declare).status.success());
    private_json(&state.join("semantic-memory-protocols").join(format!("{name}.json")), &protocol);
    let declaration = success(state, &declare);
    assert_eq!(success(state, &declare), declaration);
    let exam_path = state.join("semantic-memory-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    let before = catalog.status().await.unwrap();
    let scored = success(state, &score);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-semantic-memory");
    let metrics = &statement["metrics"];
    assert_eq!(metrics["accepted"], true);
    assert_eq!(metrics["audited_queries"], 3);
    assert_eq!(metrics["adjacency"]["classes"]["multihop"]["concepts"]["mean_recall"], 0.0);
    assert_eq!(metrics["association"]["classes"]["multihop"]["concepts"]["mean_recall"], 1.0);
    assert_eq!(metrics["association"]["classes"]["direct"]["claims"]["mean_recall"], 1.0);
    assert_eq!(metrics["association"]["inactive_attempts"], 2);
    assert_eq!(metrics["association"]["classes"]["absent"]["claims"]["nonempty_results"], 0);
    assert_eq!(metrics["verified_claims"], 9);
    assert_eq!(metrics["inventory_sha256"], Digest::of(&serde_json::to_vec(&exam.claims).unwrap()).to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(catalog.status().await.unwrap(), before);
    assert_eq!(success(state, &score), scored);
    let log = String::from_utf8(success(state, &["log", "--protocol", name])).unwrap();
    assert_eq!(log.lines().count(), 3);
    for hidden in ["private reviewed fixture", "direct target", "semantic_examiner", "fixture examiner"] {
        assert!(!log.contains(hidden));
    }
    for entry in &exam.claims {
        assert!(!log.contains(&entry.manifest.to_hex()) && !log.contains(&entry.record.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"])).unwrap();
    let receipts = state.join("semantic-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()]);

    // A resumed exam may not change the sealed access state of its claims.
    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    catalog.decide_rights(rights, RightsStatus::Withdrawn, "fixture evidence rights changed", "fixture examiner").await.unwrap();
    assert!(!command(state, &score).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name])).unwrap().lines().count(), 2);
}
