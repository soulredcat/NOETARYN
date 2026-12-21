// SPDX-License-Identifier: Apache-2.0
//! Real independent catalog retrieval over generated private records.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, EpisodeApproval, Verification};
use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_eval::memory::{evaluate_catalog_memory, CatalogMemoryBinding, CatalogMemoryExam, CatalogMemoryRecord,
    MemoryProtocol, QueryClass, RetrievalQuery};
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

fn authored_record(checkpoint: Digest, created: u64, answer: &str) -> Vec<u8> {
    let header = RecordHeader::new(checkpoint, Digest::of(b"fixture tokenizer"), 1, created, 128,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 1 }, Limits { max_new: 32, max_seconds: 1.0 }).unwrap();
    let turns = [
        RecordTurn::User { text: "Independent fixture observation".into(), recorded_unix_ms: Some(created + 1) },
        RecordTurn::Assistant { text: answer.into(), recorded_unix_ms: Some(created + 2),
            tokens: 3, stop: Stop::EndOfTurn, seconds: 0.1 },
    ];
    let mut bytes = serde_json::to_vec(&header).unwrap();
    for turn in turns {
        bytes.push(b'\n');
        bytes.extend(serde_json::to_vec(&turn).unwrap());
    }
    bytes.push(b'\n');
    bytes
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn independent_catalog_evaluator_seals_real_scan_set_and_rejects_access_changes() {
    let Some(cluster) = TestCluster::start() else { return; };
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"]);
    for dir in ["catalog-memory-protocols", "catalog-memory-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "catalog-fixture";
    let private_catalog = state.join("catalog-memory-catalogs").join(name);
    private_dir(&private_catalog);
    let cas_root = private_catalog.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    catalog.migrate().await.unwrap();
    catalog.client().batch_execute("CREATE ROLE catalog_examiner LOGIN;
        GRANT USAGE ON SCHEMA noetaryn TO catalog_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO catalog_examiner;").await.unwrap();
    let connection = cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=catalog_examiner");
    private_file(&private_catalog.join("connection"), connection.as_bytes());
    let weights = store.put_bytes(b"generated frozen checkpoint fixture").unwrap();
    let checkpoint = Manifest::new(ManifestKind::Checkpoint, vec![], vec![ObjectRef {
        role: "checkpoint.safetensors".into(), sha256: weights.digest, bytes: weights.bytes,
    }], BTreeMap::new()).unwrap().encode().unwrap();
    catalog.publish(store.clone(), &checkpoint, Verification::Full, 2).await.unwrap();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let mut record_ids = Vec::new();
    for (i, answer) in ["coffee cup", "amber lantern", "broad meadow grassland", "river stone", "extra record"].into_iter().enumerate() {
        let bytes = authored_record(weights.digest, now - 1000 + 10 * i as u64, answer);
        let path = state.join(format!("generated-{i}.jsonl"));
        private_file(&path, &bytes);
        let receipt = catalog.register_episode(store.clone(), path, checkpoint.digest, EpisodeApproval {
            reviewer: "fixture examiner".into(), evidence: "generated independent record".into(),
            retain_until_unix_ms: now + 600_000,
        }, 4096, 2).await.unwrap();
        record_ids.push(CatalogMemoryRecord::from(&receipt.episode));
    }
    let records = record_ids[..4].to_vec();
    let bytes = records[..3].iter().map(|entry| entry.bytes).sum::<u64>();
    let binding = CatalogMemoryBinding {
        format: "noetaryn.catalog-memory-binding".into(), format_version: 1,
        protocol: MemoryProtocol { format: "noetaryn.memory-protocol".into(), format_version: 1,
            name: name.into(), evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 4,
            top: 1, minimum_queries_per_class: 1, max_total_scanned_bytes: bytes * 3,
            minimum_direct_recall: 1.0, minimum_paraphrase_recall: 1.0,
            maximum_absent_hit_rate: 0.0, minimum_mrr_gain: 1.0 },
        max_scan_bytes: bytes,
    };
    let exam = CatalogMemoryExam { format: "noetaryn.catalog-memory-exam".into(), format_version: 1,
        records, queries: vec![
            RetrievalQuery { class: QueryClass::Direct, query: "amber lantern".into(),
                relevant: BTreeSet::from([record_ids[1].manifest]) },
            RetrievalQuery { class: QueryClass::Paraphrase, query: "wide meadow view".into(),
                relevant: BTreeSet::from([record_ids[2].manifest]) },
            RetrievalQuery { class: QueryClass::Absent, query: "unknown fictional location".into(), relevant: BTreeSet::new() },
        ] };
    let mut invalid = exam.clone();
    invalid.queries[0].relevant = BTreeSet::from([record_ids[1].record]);
    assert!(invalid.validate(&binding).is_err());
    let mut invalid = binding.clone();
    invalid.protocol.max_total_scanned_bytes = bytes * 3 - 1;
    assert!(exam.validate(&invalid).is_err());

    let declare = ["declare-catalog-memory", "--protocol", name];
    let score = ["score-catalog-memory", "--protocol", name];
    assert!(!command(state, &declare).status.success());
    private_json(&state.join("catalog-memory-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare);
    assert_eq!(success(state, &declare), declaration);
    let exam_path = state.join("catalog-memory-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    fs::set_permissions(private_catalog.join("connection"), fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!command(state, &score).status.success());
    fs::set_permissions(private_catalog.join("connection"), fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(!command(state, &score).status.success());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name])).unwrap().lines().count(), 1);
    // The extra active record is outside the byte-bounded prefix; even so
    // a different inventory cannot produce an accepted receipt.
    assert!(!command(state, &score).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name])).unwrap().lines().count(), 2);
    catalog.revoke_episode(&record_ids[4].manifest, "fixture examiner", "exclude extra record").await.unwrap();

    let limited = CatalogMemoryBinding { max_scan_bytes: record_ids[0].bytes, ..binding.clone() };
    let limited_score = evaluate_catalog_memory(&catalog, store.clone(), &limited, &exam).await.unwrap();
    assert!(!limited_score.metrics.accepted);
    let limited = serde_json::to_value(limited_score.metrics).unwrap();
    assert_eq!(limited["available_records"], 1);
    assert_eq!(limited["lexical"]["classes"]["direct"]["mean_recall"], 0.0);

    let before = catalog.status().await.unwrap();
    let scored = success(state, &score);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-catalog-memory");
    assert_eq!(statement["metrics"]["accepted"], true);
    assert_eq!(statement["metrics"]["available_records"], 3);
    assert_eq!(statement["metrics"]["lexical"]["records_scanned"], 9);
    assert_eq!(statement["metrics"]["lexical"]["bytes_scanned"], bytes * 3);
    assert_eq!(statement["catalog_records_sha256"], Digest::of(&serde_json::to_vec(&exam.records).unwrap()).to_hex());
    assert_eq!(statement["scan_records_sha256"], Digest::of(&serde_json::to_vec(&exam.records[..3]).unwrap()).to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    let after = catalog.status().await.unwrap();
    assert_eq!((before.objects, before.object_bytes, before.manifests, before.publications),
        (after.objects, after.object_bytes, after.manifests, after.publications));
    private_json(&exam_path, &CatalogMemoryExam { queries: vec![], ..exam.clone() });
    assert_eq!(success(state, &score), scored);
    let log = success(state, &["log", "--protocol", name]);
    let log = String::from_utf8(log).unwrap();
    assert_eq!(log.lines().count(), 3);
    for private in ["amber lantern", "wide meadow view", "unknown fictional location", "catalog_examiner"] {
        assert!(!log.contains(private));
    }
    for record in &exam.records {
        assert!(!log.contains(&record.manifest.to_hex()) && !log.contains(&record.record.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"])).unwrap();
    let receipts = state.join("catalog-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()]);

    // An interrupted score must fail if a sealed episode loses access.
    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    catalog.revoke_episode(&record_ids[2].manifest, "fixture examiner", "withdraw relevant record").await.unwrap();
    assert!(!command(state, &score).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name])).unwrap().lines().count(), 2);
}
