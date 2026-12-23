// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Output, Stdio};

use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_eval::memory::{evaluate_memory, evaluate_retention, MemoryExam, MemoryProtocol, QueryClass, RetrievalQuery,
    RetentionBinding, RetentionClass, RetentionExam, RetentionProtocol, RetentionTask};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::{ModelScorer, Scorer};
use noetaryn_learn::evaluation::windows::{Window, WindowScorer};
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::{checkpoint_bytes, TrainConfig, TrainState};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE};
use noetaryn_store::Digest;
use serde_json::Value;

const EVALUATOR: &str = env!("CARGO_BIN_EXE_noetaryn-evaluator");

fn record_turns(created: u64, pairs: &[(&str, &str)]) -> String {
    let header = RecordHeader::new(Digest::of(b"fixture checkpoint"), Digest::of(b"fixture tokenizer"),
        1, created, 128, Sampling { temperature: 0.0, top_p: 1.0, seed: 7 },
        Limits { max_new: 16, max_seconds: 1.0 }).unwrap();
    let mut result = serde_json::to_string(&header).unwrap() + "\n";
    for (i, &(question, answer)) in pairs.iter().enumerate() {
        let at = created + 2 * i as u64;
        let turns = [
            RecordTurn::User { text: question.into(), recorded_unix_ms: Some(at + 1) },
            RecordTurn::Assistant { text: answer.into(), recorded_unix_ms: Some(at + 2),
                tokens: 3, stop: Stop::EndOfTurn, seconds: 0.1 },
        ];
        for turn in turns {
            result.push_str(&(serde_json::to_string(&turn).unwrap() + "\n"));
        }
    }
    result
}

fn record(created: u64, question: &str, answer: &str) -> String {
    record_turns(created, &[(question, answer)])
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

fn retention_fixture() -> (RetentionBinding, RetentionExam, Vec<u8>, Layout, TrainState) {
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 128, d_model: 32, n_layer: 1,
        n_head: 1, d_ff: 64, steps: Steps::Shared };
    let cfg = TrainConfig { model, seed: 1, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001,
        warmup_steps: 0, weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0,
        log_every: 1, eval_every: 1, checkpoint_every: 1, tokenizer: Some(bpe.digest()), micro_batch: None,
        validation_sequences: None, corpus: None, dialogue_base: None, dialogue_packing: None, replay_per_million: None };
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, cfg.seed);
    let checkpoint = checkpoint_bytes(&cfg, &layout, &state).unwrap();
    let binding = RetentionBinding { protocol: RetentionProtocol {
        format: "noetaryn.retention-protocol".into(), format_version: 1, name: "retention-fixture".into(),
        evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), checkpoint_sha256: Digest::of(&checkpoint),
        checkpoint_bytes: checkpoint.len() as u64, tokenizer: bpe.digest(), scoring: Scoring::Cpu,
        context_tokens: 128, max_answer_tokens: 8, max_total_positions: 10_000, minimum_queries_per_class: 1,
        minimum_immediate_accuracy: 1.0, minimum_interference_accuracy: 1.0, minimum_absent_accuracy: 1.0,
        minimum_positive_gain: 1.0,
    }, tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes() };
    let exam = RetentionExam { format: "noetaryn.retention-exam".into(), format_version: 1, tasks: vec![
        RetentionTask { class: RetentionClass::Immediate, history: record(1, "Code is amber", "Noted."),
            control_history: record(1, "Code is dunes", "Noted."), evidence_turn: Some(0),
            query: "What is the code?".into(), answers: vec!["amber".into()] },
        RetentionTask { class: RetentionClass::Interference,
            history: record_turns(2, &[("Vault is violet", "Noted."), ("Talk at noon", "Sure.")]),
            control_history: record_turns(2, &[("Vault is orange", "Noted."), ("Talk at noon", "Sure.")]),
            evidence_turn: Some(0), query: "What is the vault value?".into(), answers: vec!["violet".into()] },
        RetentionTask { class: RetentionClass::Absent, history: record(3, "Weather is clear", "Noted."),
            control_history: record(3, "Weather is rainy", "Noted."), evidence_turn: None,
            query: "Where is the station?".into(), answers: vec!["Unknown".into()] },
    ] };
    (binding, exam, checkpoint, layout, state)
}

struct RetentionOracle {
    bpe: Bpe,
    prompt_lengths: Vec<Vec<usize>>,
}

impl Scorer for RetentionOracle {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("retention scoring uses generation exclusively")
    }
    fn greedy(&mut self, _: &[Vec<u32>], _: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        unreachable!("retention scoring requires the conversation stop token")
    }
}

impl WindowScorer for RetentionOracle {
    fn window_bits(&mut self, _: &[Vec<u32>], _: &[Vec<Window>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("retention scoring uses generation exclusively")
    }
    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, _: usize) -> io::Result<Vec<Vec<u32>>> {
        assert_eq!(stop, END_OF_TURN);
        self.prompt_lengths.push(prompts.iter().map(Vec::len).collect());
        Ok(prompts.iter().map(|prompt| {
            assert_eq!((prompt.first(), prompt.last()), (Some(&BOS), Some(&ASSISTANT)));
            let text = String::from_utf8(self.bpe.decode(prompt).unwrap()).unwrap();
            let reply = if text.contains("amber") { "amber" } else if text.contains("violet") { "violet" }
                else if text.contains("station") { "Unknown" } else { "wrong" };
            let mut ids = Vec::new();
            self.bpe.encoder().text(reply, &mut ids);
            assert!(ids.len() <= max_new);
            ids
        }).collect())
    }
}

#[test]
fn working_context_retention_pairs_match_and_measure_interference() {
    let (mut binding, exam, _, layout, state) = retention_fixture();
    let bpe = binding.validate().unwrap();
    let mut oracle = RetentionOracle { bpe, prompt_lengths: vec![] };
    let scored = evaluate_retention(&mut oracle, &binding, &exam, 1).unwrap();
    assert!(scored.accepted);
    assert_eq!(oracle.prompt_lengths[0], oracle.prompt_lengths[1]);
    assert!(oracle.prompt_lengths[2].iter().zip(&oracle.prompt_lengths[0]).all(|(a, b)| a < b));
    let report = serde_json::to_value(scored).unwrap();
    assert_eq!(report["positive_improved_over_control"], 2);
    assert_eq!(report["history"]["classes"]["interference"]["successes"], 1);
    assert_eq!(report["matched_control"]["classes"]["immediate"]["successes"], 0);

    let mut bad = exam.clone();
    bad.tasks[1].evidence_turn = Some(1);
    assert!(bad.validate(&binding).is_err());
    let mut bad = exam.clone();
    bad.tasks[0].control_history = record(1, "Code is amber", "Noted.");
    assert!(bad.validate(&binding).is_err());
    let mut bad = exam.clone();
    bad.tasks[0].control_history = record(1, "Code is sand", "Noted.");
    assert!(bad.validate(&binding).is_err());
    let mut bad = exam.clone();
    bad.tasks[0].query = "Is it amber?".into();
    assert!(bad.validate(&binding).is_err());
    binding.protocol.max_total_positions = 1;
    assert!(exam.validate(&binding).is_err());
    binding.protocol.max_total_positions = 10_000;
    binding.protocol.context_tokens = 15;
    assert!(exam.validate(&binding).is_err());
    binding.protocol.context_tokens = 128;

    let cpu = evaluate_retention(&mut ModelScorer { layout: &layout, params: &state.params }, &binding, &exam, 1).unwrap();
    if let Ok(mut device) = InferEngine::new(&layout, &state.params, 0, EVALUATION_SHARE) {
        let gpu = evaluate_retention(&mut device, &binding, &exam, 1).unwrap();
        let (cpu, gpu) = (serde_json::to_value(cpu).unwrap(), serde_json::to_value(gpu).unwrap());
        for condition in ["history", "matched_control", "offline"] {
            assert_eq!(cpu[condition]["classes"], gpu[condition]["classes"]);
            assert_eq!(cpu[condition]["generated_tokens"], gpu[condition]["generated_tokens"]);
        }
        eprintln!("Frozen retention fixture agreed on CPU and CUDA.");
    }
}

fn checkpoint_command(state: &Path, args: &[&str], checkpoint: &[u8]) -> Output {
    let mut child = Command::new(EVALUATOR).env("NOETARYN_EVAL_STATE", state).args(args)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let written = child.stdin.take().unwrap().write_all(checkpoint);
    let output = child.wait_with_output().unwrap();
    if let Err(error) = written {
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    }
    output
}

#[test]
fn retention_evaluator_binds_frozen_checkpoint_and_seals_private_trials() {
    let state = tempfile::tempdir().unwrap();
    let state = state.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"]);
    private_dir(&state.join("retention-protocols"));
    private_dir(&state.join("retention-exams"));
    let (binding, exam, checkpoint, _, _) = retention_fixture();
    let name = binding.protocol.name.as_str();
    let declare = ["declare-retention", "--protocol", name];
    let score = ["score-retention", "--protocol", name];
    assert!(!command(state, &declare).status.success());
    private_json(&state.join("retention-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare);
    assert_eq!(success(state, &declare), declaration);
    let exam_path = state.join("retention-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    assert!(!checkpoint_command(state, &score, b"wrong").status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name])).unwrap().lines().count(), 1);
    let output = checkpoint_command(state, &score, &checkpoint);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let envelope: Value = serde_json::from_slice(&output.stdout).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["candidate"]["sha256"], binding.protocol.checkpoint_sha256.to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    let metrics = &statement["metrics"];
    assert_eq!(metrics["history"]["prompt_tokens"], metrics["matched_control"]["prompt_tokens"]);
    assert_eq!(metrics["positive_trials"], 2);
    assert_eq!(metrics["history"]["classes"]["absent"]["trials"], 1);
    assert_eq!(success(state, &score), output.stdout);
    let log = success(state, &["log", "--protocol", name]);
    let log = String::from_utf8(log).unwrap();
    assert_eq!(log.lines().count(), 3);
    for private in ["amber", "violet", "What is the vault value?", "Where is the station?"] {
        assert!(!log.contains(private));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"])).unwrap();
    let receipts = state.join("retention-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()]);

    let dir = state.join("protocols").join(name);
    fs::write(dir.join("log.jsonl"), log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n").unwrap();
    let stored = dir.join("retention-exam.json");
    let exact = fs::read(&stored).unwrap();
    let mut altered = exam;
    altered.tasks.reverse();
    private_json(&stored, &altered);
    assert!(!checkpoint_command(state, &score, &checkpoint).status.success());
    fs::write(&stored, exact).unwrap();
    let recovered = checkpoint_command(state, &score, &checkpoint);
    assert!(recovered.status.success());
    let recovered: Value = serde_json::from_slice(&recovered.stdout).unwrap();
    let recovered: Value = serde_json::from_str(recovered["statement"].as_str().unwrap()).unwrap();
    assert_eq!(recovered["exam"], statement["exam"]);
    assert_eq!(recovered["metrics"]["history"]["classes"], metrics["history"]["classes"]);
}
