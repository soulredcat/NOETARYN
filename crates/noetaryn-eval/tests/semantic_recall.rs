// SPDX-License-Identifier: Apache-2.0
//! Frozen decoder comparison through native reviewed graph retrieval.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, ReviewStatus, RightsStatus, SemanticApproval, SemanticInfo, Verification};
use noetaryn_cognition::semantic::{concept_identity, SemanticRecord, SemanticSource, SEMANTIC_FORMAT};
use noetaryn_eval::memory::{evaluate_semantic_recall, FrozenContextSpec, SemanticRecallBinding, SemanticRecallExam, SemanticRecallTask, SemanticMemoryExam, SemanticMemoryProtocol, SemanticQuery, SemanticQueryClass};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::{ModelScorer, Scorer};
use noetaryn_learn::evaluation::windows::{Window, WindowScorer};
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::{checkpoint_bytes, TrainConfig, TrainState};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};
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

fn command(state: &Path, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(EVALUATOR).env("NOETARYN_EVAL_STATE", state).args(args)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let written = child.stdin.take().unwrap().write_all(input);
    let output = child.wait_with_output().unwrap();
    if let Err(error) = written {
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert!(!output.status.success());
    }
    output
}

fn success(state: &Path, args: &[&str], input: &[u8]) -> Vec<u8> {
    let out = command(state, args, input);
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

fn fixture_candidate(bpe: &Bpe) -> (Vec<u8>, Layout, TrainState) {
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 2048, d_model: 16,
        n_layer: 1, n_head: 1, d_ff: 32, steps: Steps::Shared };
    let cfg = TrainConfig { model, seed: 1, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001,
        warmup_steps: 0, weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0,
        log_every: 1, eval_every: 1, checkpoint_every: 1, tokenizer: Some(bpe.digest()), micro_batch: None,
        validation_sequences: None, corpus: None, dialogue_base: None, dialogue_packing: None, replay_per_million: None };
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, cfg.seed);
    (checkpoint_bytes(&cfg, &layout, &state).unwrap(), layout, state)
}

/// Deterministic fixture oracle exercises context assembly independently of
/// the randomly initialized frozen model used for the native engine checks.
struct SemanticOracle<'a> {
    bpe: &'a Bpe,
    batches: Vec<Vec<String>>,
}

impl Scorer for SemanticOracle<'_> {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("recall uses generation only")
    }
    fn greedy(&mut self, _: &[Vec<u32>], _: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        unreachable!("recall uses the conversation stop")
    }
}

impl WindowScorer for SemanticOracle<'_> {
    fn window_bits(&mut self, _: &[Vec<u32>], _: &[Vec<Window>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("recall uses generation only")
    }
    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, _: usize) -> io::Result<Vec<Vec<u32>>> {
        assert_eq!(stop, END_OF_TURN);
        let messages: Vec<_> = prompts.iter().map(|prompt| {
            assert_eq!((prompt.first(), prompt.last()), (Some(&BOS), Some(&ASSISTANT)));
            assert_eq!(prompt.iter().filter(|&&token| token == BOS).count(), 1);
            assert_eq!(prompt.iter().filter(|&&token| token == USER).count(), 1);
            String::from_utf8(self.bpe.decode(prompt).unwrap()).unwrap()
        }).collect();
        let outputs = messages.iter().map(|message| {
            let answer = if message.contains("blue root?") && message.contains("\"object\":\"amber\"") { "amber" }
                else if message.contains("project identifier?") && message.contains("\"object\":\"violet\"") { "violet" }
                else if message.contains("station identifier?") { "Unknown" } else { "wrong" };
            let mut ids = Vec::new();
            self.bpe.encoder().text(answer, &mut ids);
            assert!(ids.len() <= max_new);
            ids
        }).collect();
        self.batches.push(messages);
        Ok(outputs)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reviewed_semantic_recall_preserves_records_and_signs_frozen_comparisons() {
    let Some(cluster) = TestCluster::start() else { return; };
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"], b"");
    for dir in ["semantic-recall-protocols", "semantic-recall-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "semantic-recall-fixture";
    let private_catalog = state.join("catalog-memory-catalogs").join(name);
    private_dir(&private_catalog);
    let cas_root = private_catalog.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    catalog.migrate().await.unwrap();
    catalog.client().batch_execute("CREATE ROLE semantic_recall_examiner LOGIN;
        GRANT USAGE ON SCHEMA noetaryn TO semantic_recall_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO semantic_recall_examiner;").await.unwrap();
    let connection = cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=semantic_recall_examiner");
    private_file(&private_catalog.join("connection"), connection.as_bytes());
    let (source, rights) = dataset(&mut catalog, store.clone(), b"generated reviewed graph source").await;
    let (withdrawn, withdrawn_rights) = dataset(&mut catalog, store.clone(), b"generated withdrawn source").await;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let mut graph = BTreeMap::new();
    let mut records = BTreeMap::new();
    for (from, to, backing, status) in [
        ("blue root", "amber", source, ReviewStatus::Supported),
        ("blue root", "gray", source, ReviewStatus::Uncertain),
        ("project", "lab", source, ReviewStatus::Supported),
        ("lab", "violet", source, ReviewStatus::Supported),
        ("lab", "orange", source, ReviewStatus::Disputed),
        ("lab", "blocked", withdrawn, ReviewStatus::Supported),
        ("station", "hidden", withdrawn, ReviewStatus::Supported),
    ] {
        let record = observation(backing, now, from, to);
        let claim = admit(&mut catalog, store.clone(), &state.join("claim.json"), &record, status, now + 600_000).await;
        records.insert((from, to), String::from_utf8(record.canonical_bytes().unwrap()).unwrap());
        graph.insert((from, to), claim.manifest);
    }
    catalog.decide_rights(withdrawn_rights, RightsStatus::Withdrawn, "fixture withdrawal", "fixture examiner").await.unwrap();
    let claims = catalog.semantic_inventory(None, 100).await.unwrap();
    let active_bytes: u64 = claims.iter().filter(|claim| claim.active)
        .map(|claim| store.size(&claim.record).unwrap().unwrap()).sum();
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let (checkpoint, layout, weights) = fixture_candidate(&bpe);
    let mut binding = SemanticRecallBinding {
        format: "noetaryn.semantic-recall-binding".into(), format_version: 1,
        graph: SemanticMemoryProtocol { format: "noetaryn.semantic-memory-protocol".into(), format_version: 1,
            name: name.into(), evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 20, depth_limit: 3,
            max_total_scanned_claims: 120, max_verified_bytes: 1 << 20, minimum_queries_per_class: 1,
            minimum_direct_recall: 1.0, minimum_multihop_recall: 1.0, minimum_claim_recall: 1.0,
            maximum_absent_hit_rate: 0.0, minimum_multihop_gain: 1.0 },
        candidate: FrozenContextSpec { checkpoint_sha256: Digest::of(&checkpoint), checkpoint_bytes: checkpoint.len() as u64,
            tokenizer: bpe.digest(), scoring: Scoring::Cpu, context_tokens: 2048, max_answer_tokens: 8, max_total_positions: 15000 },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes(),
        max_context_bytes: active_bytes, max_total_context_bytes: active_bytes * 3,
        minimum_direct_accuracy: 1.0, minimum_multihop_accuracy: 1.0, minimum_absent_accuracy: 1.0, minimum_multihop_gain: 1.0,
    };
    let id = |label| concept_identity(label).unwrap();
    let exam = SemanticRecallExam { format: "noetaryn.semantic-recall-exam".into(), format_version: 1,
        retrieval: SemanticMemoryExam { format: "noetaryn.semantic-memory-exam".into(), format_version: 1, claims,
            queries: vec![
                SemanticQuery { class: SemanticQueryClass::Direct, root: id("blue root"),
                    relevant_concepts: BTreeSet::from([id("amber"), id("gray")]),
                    relevant_claims: BTreeSet::from([graph[&("blue root", "amber")], graph[&("blue root", "gray")]]) },
                SemanticQuery { class: SemanticQueryClass::Multihop, root: id("project"),
                    relevant_concepts: BTreeSet::from([id("violet")]),
                    relevant_claims: BTreeSet::from([graph[&("project", "lab")], graph[&("lab", "violet")]]) },
                SemanticQuery { class: SemanticQueryClass::Absent, root: id("station"),
                    relevant_concepts: BTreeSet::new(), relevant_claims: BTreeSet::new() },
            ] },
        tasks: [("Which code is supported for blue root?", "amber"), ("What is the project identifier?", "violet"),
            ("What is the station identifier?", "Unknown")].into_iter().map(|(question, answer)|
            SemanticRecallTask { question: question.into(), answers: vec![answer.into()] }).collect(),
    };
    let mut invalid = exam.clone();
    invalid.tasks[0].question = "Is amber the code?".into();
    assert!(invalid.validate(&binding).is_err());
    let mut oracle = SemanticOracle { bpe: &bpe, batches: vec![] };
    let result = evaluate_semantic_recall(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(result.accepted);
    let report = serde_json::to_value(result).unwrap();
    assert_eq!(report["retrieval"]["verified_claims"], 5);
    assert_eq!(report["association"]["context"]["included_claims"], 5);
    assert_eq!(report["association"]["context"]["included_disputed"], 1);
    assert_eq!(report["association"]["context"]["included_uncertain"], 1);
    assert_eq!(report["multihop_improved_over_adjacency"], 1);
    assert_eq!(oracle.batches.len(), 3);
    let adjacent = &oracle.batches[0];
    let associated = &oracle.batches[1];
    let offline = &oracle.batches[2];
    assert!(associated[0].contains(&records[&("blue root", "amber")]));
    assert!(associated[0].contains(&format!("Claim {} review=uncertain\n{}", graph[&("blue root", "gray")], records[&("blue root", "gray")])));
    assert!(associated[1].contains(&records[&("lab", "violet")]));
    assert!(associated[1].contains(&format!("Claim {} review=disputed\n{}", graph[&("lab", "orange")], records[&("lab", "orange")])));
    assert!(!adjacent[1].contains("violet") && !associated[1].contains("blocked"));
    assert_eq!(associated[2], offline[2]);
    assert_eq!(adjacent[2], offline[2]);
    assert!(offline.iter().all(|text| !text.contains("Reviewed observations")));

    binding.max_context_bytes = 1;
    let limited = evaluate_semantic_recall(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(!limited.accepted);
    let limited = serde_json::to_value(limited).unwrap();
    assert_eq!(limited["association"]["context"]["included_claims"], 0);
    assert_eq!(limited["association"]["context"]["byte_limit_stops"], 2);
    binding.max_context_bytes = active_bytes;
    binding.candidate.context_tokens = 128;
    let limited = evaluate_semantic_recall(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert_eq!(serde_json::to_value(limited).unwrap()["association"]["context"]["token_limit_stops"], 2);
    binding.candidate.context_tokens = 2048;
    binding.max_total_context_bytes = active_bytes;
    let calls = oracle.batches.len();
    assert!(evaluate_semantic_recall(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    binding.max_total_context_bytes = active_bytes * 3;
    binding.candidate.max_total_positions = 1;
    assert!(evaluate_semantic_recall(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    binding.candidate.max_total_positions = 15000;

    let cpu = evaluate_semantic_recall(&mut ModelScorer { layout: &layout, params: &weights.params },
        &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    if let Ok(mut gpu) = InferEngine::new(&layout, &weights.params, 0, EVALUATION_SHARE) {
        let cuda = evaluate_semantic_recall(&mut gpu, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
        let (cpu, cuda) = (serde_json::to_value(cpu).unwrap(), serde_json::to_value(cuda).unwrap());
        for condition in ["adjacency", "association"] {
            assert_eq!(cpu[condition]["answers"]["classes"], cuda[condition]["answers"]["classes"]);
            assert_eq!(cpu[condition]["answers"]["generated_tokens"], cuda[condition]["answers"]["generated_tokens"]);
        }
        assert_eq!(cpu["offline"]["classes"], cuda["offline"]["classes"]);
        eprintln!("Semantic recall fixture agreed on CPU and CUDA.");
    }
    let declare = ["declare-semantic-recall", "--protocol", name];
    let score = ["score-semantic-recall", "--protocol", name];
    assert!(!command(state, &declare, b"").status.success());
    private_json(&state.join("semantic-recall-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare, b"");
    assert_eq!(success(state, &declare, b""), declaration);
    let exam_path = state.join("semantic-recall-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    assert!(!command(state, &score, b"wrong checkpoint").status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 1);
    let before = catalog.status().await.unwrap();
    let scored = success(state, &score, &checkpoint);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-semantic-recall");
    assert_eq!(statement["candidate"]["sha256"], binding.candidate.checkpoint_sha256.to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(statement["metrics"]["retrieval"]["accepted"], true);
    assert_eq!(statement["metrics"]["association"]["context"]["included_claims"], 5);
    assert_eq!(catalog.status().await.unwrap(), before);
    assert_eq!(success(state, &score, b""), scored);
    let log = String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap();
    assert_eq!(log.lines().count(), 3);
    for secret in ["amber", "violet", "blue root", "station identifier?", "semantic_recall_examiner", "private reviewed fixture"] {
        assert!(!log.contains(secret));
    }
    for claim in &exam.retrieval.claims {
        assert!(!log.contains(&claim.record.to_hex()) && !log.contains(&claim.manifest.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"], b"")).unwrap();
    let receipts = state.join("semantic-recall-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()], b"");
    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    catalog.decide_rights(rights, RightsStatus::Withdrawn, "fixture rights changed", "fixture examiner").await.unwrap();
    assert!(!command(state, &score, &checkpoint).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 2);
}
