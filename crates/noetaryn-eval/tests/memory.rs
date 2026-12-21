// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_eval::memory::{evaluate_memory, MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery};
use noetaryn_store::Digest;
use serde_json::Value;

const EVALUATOR: &str = env!("CARGO_BIN_EXE_noetaryn-evaluator");

fn record(created: u64, question: &str, answer: &str) -> String {
    let header = RecordHeader::new(Digest::of(b"fixture checkpoint"), Digest::of(b"fixture tokenizer"),
        1, created, 128, Sampling { temperature: 0.0, top_p: 1.0, seed: 7 },
        Limits { max_new: 16, max_seconds: 1.0 }).unwrap();
    let turns = [
        RecordTurn::User { text: question.into(), recorded_unix_ms: Some(created + 1) },
        RecordTurn::Assistant { text: answer.into(), recorded_unix_ms: Some(created + 2),
            tokens: 3, stop: Stop::EndOfTurn, seconds: 0.1 },
    ];
    let mut result = serde_json::to_string(&header).unwrap() + "\n";
    for turn in turns {
        result.push_str(&(serde_json::to_string(&turn).unwrap() + "\n"));
    }
    result
}

fn protocol() -> MemoryProtocol {
    MemoryProtocol {
        format: "noetaryn.memory-protocol".into(), format_version: 1, name: "fixture-memory".into(),
        evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 3, top: 1,
        minimum_queries_per_class: 1, max_total_scanned_bytes: 1 << 20,
        minimum_direct_recall: 1.0, minimum_paraphrase_recall: 1.0,
        maximum_absent_hit_rate: 0.0, minimum_mrr_gain: 1.0,
    }
}

fn exam() -> MemoryExam {
    let distractor = record(1, "Private fixture unrelated", "Coffee");
    let direct = record(2, "Amber lantern", "Glass");
    let paraphrase = record(3, "Broad meadow", "Open grassland");
    let judgments = vec![
        RetrievalQuery { class: QueryClass::Direct, query: "amber lantern".into(),
            relevant: BTreeSet::from([Digest::of(direct.as_bytes())]) },
        RetrievalQuery { class: QueryClass::Paraphrase, query: "meadow with wide view".into(),
            relevant: BTreeSet::from([Digest::of(paraphrase.as_bytes())]) },
        RetrievalQuery { class: QueryClass::Absent, query: "unknown fictional location".into(), relevant: BTreeSet::new() },
    ];
    MemoryExam { format: "noetaryn.memory-exam".into(), format_version: 1,
        records: vec![paraphrase, direct, distractor], queries: judgments }
}

#[test]
fn fixed_scan_budgets_and_relevance_are_independently_scored() {
    let p = protocol();
    let e = exam();
    let result = evaluate_memory(&p, &e).unwrap();
    assert!(result.accepted);
    let report = serde_json::to_value(result).unwrap();
    assert_eq!(report["lexical"]["classes"]["direct"]["mean_recall"], 1.0);
    assert_eq!(report["lexical"]["classes"]["paraphrase"]["mean_reciprocal_rank"], 1.0);
    assert_eq!(report["lexical"]["classes"]["absent"]["nonempty_results"], 0);
    assert_eq!(report["lexical"]["classes"]["direct"]["relevant_hit_rate"]["successes"], 1);
    assert!(report["lexical"]["classes"]["absent"]["mean_recall"].is_null());
    assert_eq!(report["observation_order"]["classes"]["direct"]["mean_recall"], 0.0);
    assert_eq!(report["observation_order"]["classes"]["absent"]["nonempty_results"], 1);
    assert_eq!(report["lexical"]["records_scanned"], 9);
    assert_eq!(report["lexical"]["bytes_scanned"], e.records.iter().map(String::len).sum::<usize>() * 3);
    assert_eq!(report["observation_order"]["bytes_scanned"], 0);

    let limited = MemoryProtocol { scan_limit: 2, ..p.clone() };
    let result = evaluate_memory(&limited, &e).unwrap();
    assert!(!result.accepted);
    assert_eq!(serde_json::to_value(result).unwrap()["lexical"]["classes"]["paraphrase"]["mean_recall"], 0.0);

    let mut wrong = e.clone();
    wrong.queries[0].relevant = BTreeSet::from([Digest::of(b"unknown")]);
    assert!(wrong.validate(&p).is_err());
    let mut wrong = e.clone();
    wrong.queries[2].relevant = wrong.queries[0].relevant.clone();
    assert!(wrong.validate(&p).is_err());
    let mut wrong = e.clone();
    wrong.records[0].pop();
    assert!(wrong.validate(&p).is_err());
    let mut wrong = e.clone();
    wrong.queries.pop();
    assert!(wrong.validate(&p).is_err());
    let mut wrong = e.clone();
    wrong.records.push(wrong.records[0].clone());
    assert!(wrong.validate(&p).is_err());
    let mut wrong = e.clone();
    wrong.queries.push(wrong.queries[0].clone());
    assert!(wrong.validate(&p).is_err());
    assert!(e.validate(&MemoryProtocol { max_total_scanned_bytes: 1, ..p }).is_err());
}

fn command(state: &Path, args: &[&str]) -> Output {
    Command::new(EVALUATOR).env("NOETARYN_EVAL_STATE", state).args(args)
        .output().unwrap()
}

fn success(state: &Path, args: &[&str]) -> Vec<u8> {
    let out = command(state, args);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

fn private_dir(path: &Path) {
    fs::create_dir(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn private_json(path: &Path, value: &impl serde::Serialize) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

#[test]
fn examiner_private_protocol_binds_binary_seals_once_and_recovers_signed_aggregates() {
    let state = tempfile::tempdir().unwrap();
    let state = state.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    let init: Value = serde_json::from_slice(&success(state, &["init"])).unwrap();
    let signers = state.join("allowed-signers");
    fs::write(&signers, init["allowed_signers"].as_str().unwrap()).unwrap();
    private_dir(&state.join("memory-protocols"));
    private_dir(&state.join("memory-exams"));
    let name = "fixture-memory";
    let declare = ["declare-memory", "--protocol", name];
    let score = ["score-memory", "--protocol", name];

    assert!(!command(state, &declare).status.success());
    let protocol_path = state.join("memory-protocols").join(format!("{name}.json"));
    let p = protocol();
    private_json(&protocol_path, &MemoryProtocol { evaluator_sha256: Digest::of(b"another binary"), ..p.clone() });
    assert!(!command(state, &declare).status.success());
    private_json(&protocol_path, &p);
    fs::set_permissions(&protocol_path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!command(state, &declare).status.success());
    fs::set_permissions(&protocol_path, fs::Permissions::from_mode(0o600)).unwrap();

    let declared = success(state, &declare);
    assert_eq!(success(state, &declare), declared);
    assert!(!command(state, &score).status.success());
    let exam_path = state.join("memory-exams").join(format!("{name}.json"));
    let e = exam();
    private_json(&exam_path, &e);
    let scored = success(state, &score);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-memory");
    assert_eq!(statement["metrics"]["accepted"], true);
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(statement["evaluator"]["binary_sha256"], p.evaluator_sha256.to_hex());
    private_json(&exam_path, &MemoryExam { queries: vec![], ..e });
    assert_eq!(success(state, &score), scored);

    let log = success(state, &["log", "--protocol", name]);
    let text = String::from_utf8(log.clone()).unwrap();
    assert_eq!(text.lines().count(), 3);
    for private in ["Private fixture unrelated", "amber lantern", "unknown fictional location", "meadow with wide view"] {
        assert!(!text.contains(private));
    }
    let file = state.join("receipts.jsonl");
    fs::write(&file, log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), file.to_str().unwrap()]);

    // Emulate interruption after the seal, before the scoring statement.
    let dir = state.join("protocols").join(name);
    let sealed_log = text.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(dir.join("log.jsonl"), sealed_log).unwrap();
    let stored = dir.join("memory-exam.json");
    let exact = fs::read(&stored).unwrap();
    let mut altered = exam();
    altered.records.reverse();
    private_json(&stored, &altered);
    assert!(!command(state, &score).status.success());
    fs::write(&stored, exact).unwrap();
    let recovered: Value = serde_json::from_slice(&success(state, &score)).unwrap();
    let recovered: Value = serde_json::from_str(recovered["statement"].as_str().unwrap()).unwrap();
    assert_eq!(recovered["exam"], statement["exam"]);
    assert_eq!(recovered["metrics"]["rules"], statement["metrics"]["rules"]);
    assert_eq!(recovered["metrics"]["lexical"]["classes"], statement["metrics"]["lexical"]["classes"]);
}
