// SPDX-License-Identifier: Apache-2.0
//! Independent frozen procedural transfer through the native catalog and CAS.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, MemoryApproval, ReviewStatus, RightsStatus, ProcedureInfo, Verification};
use noetaryn_cognition::semantic::concept_identity;
use noetaryn_cognition::procedure::{ProcedureRecord, PROCEDURE_FORMAT};
use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_eval::memory::{evaluate_procedure_transfer, FrozenContextSpec, ProcedureTransferBinding, ProcedureTransferExam, ProcedureTransferTask, ProcedureTransferClass};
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

async fn dataset(catalog: &mut Catalog, store: Arc<LocalCas>, body: &[u8]) -> (MemorySource, i64) {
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
    (MemorySource { manifest: manifest.digest, object: object.digest }, provenance)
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

fn procedure(source: MemorySource, now: u64, task: &str, instruction: &str) -> ProcedureRecord {
    ProcedureRecord { format: PROCEDURE_FORMAT.into(), format_version: 1, task: task.into(), skill: "sequence operation".into(),
        applicability: "Nonempty symbol sequence".into(), steps: vec![instruction.into()], expected_result: "Transformed input".into(),
        observed_unix_ms: now - 10, sources: vec![source], supersedes: None }
}

async fn admit(catalog: &mut Catalog, store: Arc<LocalCas>, path: &Path, record: &ProcedureRecord,
    deadline: u64) -> ProcedureInfo {
    private_file(path, &record.canonical_bytes().unwrap());
    catalog.register_procedure(store, path.to_path_buf(), MemoryApproval { reviewer: "fixture examiner".into(),
        evidence: "explicit generated procedure review".into(), status: ReviewStatus::Supported, retain_until_unix_ms: deadline }, 2).await.unwrap().procedure
}

/// The fixture oracle applies an instruction to new inputs, rather than
/// extracting a stored answer. The real frozen engines are also exercised.
struct TransferOracle<'a> {
    bpe: &'a Bpe,
    batches: Vec<Vec<String>>,
}

impl Scorer for TransferOracle<'_> {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("transfer uses generation only")
    }
    fn greedy(&mut self, _: &[Vec<u32>], _: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        unreachable!("transfer uses the conversation stop")
    }
}

impl WindowScorer for TransferOracle<'_> {
    fn window_bits(&mut self, _: &[Vec<u32>], _: &[Vec<Window>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("transfer uses generation only")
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
            let answer = if message.contains("unknown station code") { "Unknown".to_owned() }
                else if let Some((_, supplied)) = message.split_once("input=") {
                    let mut symbols: Vec<_> = supplied.chars().filter(|c| c.is_ascii_uppercase()).collect();
                    if message.contains("Reverse input symbols") { symbols.reverse(); }
                    else if message.contains("Rotate input symbols.") { symbols.rotate_left(1); }
                    symbols.into_iter().collect()
                } else { "wrong".into() };
            let mut ids = Vec::new();
            self.bpe.encoder().text(&answer, &mut ids);
            assert!(ids.len() <= max_new);
            ids
        }).collect();
        self.batches.push(messages);
        Ok(outputs)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn procedure_transfer_audits_lookup_matches_controls_and_signs_only_aggregates() {
    let Some(cluster) = TestCluster::start() else { return; };
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"], b"");
    for dir in ["procedure-transfer-protocols", "procedure-transfer-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "procedure-transfer-fixture";
    let private_catalog = state.join("catalog-memory-catalogs").join(name);
    private_dir(&private_catalog);
    let cas_root = private_catalog.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    catalog.migrate().await.unwrap();
    catalog.client().batch_execute("CREATE ROLE procedure_examiner LOGIN;
        GRANT USAGE ON SCHEMA noetaryn TO procedure_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO procedure_examiner;").await.unwrap();
    let connection = cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=procedure_examiner");
    private_file(&private_catalog.join("connection"), connection.as_bytes());
    let (source, rights) = dataset(&mut catalog, store.clone(), b"generated reviewed instruction source").await;
    let (withdrawn, withdrawn_rights) = dataset(&mut catalog, store.clone(), b"generated withdrawn source").await;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let target = procedure(source, now, "reverse stream", "Reverse input symbols");
    let control = procedure(source, now, "rotate streams", "Rotate input symbols.");
    let path = state.join("procedure.json");
    let deadline = now + 600_000;
    let target_info = admit(&mut catalog, store.clone(), &path, &target, deadline).await;
    let control_info = admit(&mut catalog, store.clone(), &path, &control, deadline).await;
    let longer = procedure(source, now, "longer control", "Rotate input symbols before reaching the final outcome.");
    admit(&mut catalog, store.clone(), &path, &longer, deadline).await;
    let disclosed = procedure(source, now, "copy example", "Return NALP verbatim.");
    admit(&mut catalog, store.clone(), &path, &disclosed, deadline).await;
    let blocked = procedure(withdrawn, now, "reverse stream", "Blocked instruction must never appear");
    admit(&mut catalog, store.clone(), &path, &blocked, deadline).await;
    let absent = procedure(withdrawn, now, "station", "Withdrawn station instructions");
    admit(&mut catalog, store.clone(), &path, &absent, deadline).await;
    catalog.decide_rights(withdrawn_rights, RightsStatus::Withdrawn, "fixture withdrawal", "fixture examiner").await.unwrap();
    let procedures = catalog.procedure_inventory(None, 100).await.unwrap();
    let target_bytes = target.canonical_bytes().unwrap();
    let control_bytes = control.canonical_bytes().unwrap();
    assert_eq!(target_bytes.len(), control_bytes.len());
    let active_bytes = target_bytes.len() as u64 + control_bytes.len() as u64;
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let (checkpoint, layout, weights) = fixture_candidate(&bpe);
    let mut binding = ProcedureTransferBinding {
        format: "noetaryn.procedure-transfer-binding".into(), format_version: 1, name: name.into(),
        evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()),
        candidate: FrozenContextSpec { checkpoint_sha256: Digest::of(&checkpoint), checkpoint_bytes: checkpoint.len() as u64,
            tokenizer: bpe.digest(), scoring: Scoring::Cpu, context_tokens: 2048, max_answer_tokens: 8, max_total_positions: 15000 },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes(),
        scan_limit: 20, max_total_scanned: 120, max_verified_bytes: 1 << 20,
        max_context_bytes: active_bytes, max_total_context_bytes: active_bytes * 5, minimum_queries_per_class: 1,
        minimum_application_recall: 1.0, minimum_transfer_recall: 1.0, maximum_absent_hit_rate: 0.0,
        minimum_application_context_hit: 1.0, minimum_transfer_context_hit: 1.0, minimum_application_accuracy: 1.0,
        minimum_transfer_accuracy: 1.0, minimum_absent_accuracy: 1.0, minimum_transfer_gain_over_control: 1.0,
        minimum_transfer_gain_over_offline: 1.0,
    };
    let id = |label| concept_identity(label).unwrap();
    let exam = ProcedureTransferExam { format: "noetaryn.procedure-transfer-exam".into(), format_version: 1, procedures,
        tasks: [
            (ProcedureTransferClass::Application, "reverse stream", "Apply the skill to input=ABCD", "DCBA"),
            (ProcedureTransferClass::Transfer, "reverse stream", "Apply the skill in an unseen exercise, input=PLAN", "NALP"),
            (ProcedureTransferClass::Absent, "station", "What is the unknown station code?", "Unknown"),
        ].into_iter().map(|(class, task, question, answer)| ProcedureTransferTask { class, task: id(task), control_task: id("rotate streams"),
            relevant: if class == ProcedureTransferClass::Absent { BTreeSet::new() } else { BTreeSet::from([target_info.manifest]) },
            question: question.into(), answers: vec![answer.into()] }).collect(),
    };
    let mut invalid = exam.clone();
    invalid.tasks[0].question = "Is DCBA the answer?".into();
    assert!(invalid.validate(&binding).is_err());
    let mut numeric = exam.clone();
    numeric.tasks[0].question = "What is the remainder of 12?".into();
    numeric.tasks[0].answers = vec!["2".into()];
    assert!(numeric.validate(&binding).is_ok());
    numeric.tasks[0].question = "Is 2 the answer?".into();
    assert!(numeric.validate(&binding).is_err());
    let mut invalid = exam.clone();
    invalid.tasks[0].control_task = invalid.tasks[0].task;
    assert!(invalid.validate(&binding).is_err());
    let mut invalid = exam.clone();
    invalid.tasks[0].relevant.insert(control_info.manifest);
    assert!(invalid.validate(&binding).is_err());
    let mut oracle = TransferOracle { bpe: &bpe, batches: vec![] };
    let result = evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(result.accepted);
    let report = serde_json::to_value(result).unwrap();
    assert_eq!(report["audit"]["verified_records"], 2);
    assert_eq!(report["audit"]["audited_lookups"], 6);
    assert_eq!(report["audit"]["inventory_sha256"], Digest::of(&serde_json::to_vec(&exam.procedures).unwrap()).to_hex());
    assert_eq!(report["target"]["lookup"]["inactive_attempts"], 3);
    assert_eq!(report["target"]["context"]["included_steps"], 2);
    assert_eq!(report["control"]["context"]["included_steps"], 3);
    assert_eq!(report["matched_positive_prompts"]["transfer"]["successes"], 1);
    assert_eq!(report["transfer_gain_over_control"]["improved"], 1);
    assert_eq!(report["transfer_gain_over_offline"]["improved"], 1);
    assert_eq!(oracle.batches.len(), 3);
    for prompt in &oracle.batches[0][..2] {
        assert!(prompt.contains(&format!("Procedure {} review=supported\n{}", target_info.manifest, String::from_utf8_lossy(&target_bytes))));
        assert!(!prompt.contains("Blocked instruction"));
    }
    assert!(oracle.batches[1].iter().all(|prompt| prompt.contains(&String::from_utf8_lossy(&control_bytes).into_owned())));
    assert_eq!(oracle.batches[0][2], oracle.batches[2][2]);
    assert!(oracle.batches[2].iter().all(|prompt| !prompt.contains("Reviewed procedures")));

    binding.scan_limit = 1;
    binding.max_total_scanned = 6;
    let bounded = evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    let bounded = serde_json::to_value(bounded).unwrap();
    assert_eq!(bounded["audit"]["audited_lookups"], 6);
    assert_eq!(bounded["target"]["lookup"]["scan_limit_stops"], 2);
    assert_eq!(bounded["target"]["lookup"]["scanned_records"], 3);
    binding.scan_limit = 20;
    binding.max_total_scanned = 120;

    let mut unmatched = exam.clone();
    unmatched.tasks[1].control_task = id("longer control");
    let mismatch = evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &unmatched, 1).await.unwrap();
    assert!(!mismatch.accepted);
    assert_eq!(serde_json::to_value(mismatch).unwrap()["rules"]["matched_positive_prompts"], false);
    let calls = oracle.batches.len();
    let mut leaked = exam.clone();
    leaked.tasks[1].control_task = id("copy example");
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &leaked, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    let mut missing = exam.clone();
    missing.procedures.retain(|entry| entry.task != id("copy example"));
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &missing, 1).await.is_err());
    binding.max_verified_bytes = 1;
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    binding.max_verified_bytes = 1 << 20;
    binding.max_total_scanned = 1;
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    binding.max_total_scanned = 120;
    assert_eq!(oracle.batches.len(), calls);
    binding.max_context_bytes = 1;
    let limit = evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(!limit.accepted);
    let limit = serde_json::to_value(limit).unwrap();
    assert_eq!(limit["target"]["context"]["byte_limit_stops"], 2);
    assert_eq!(limit["rules"]["transfer_context_hit"], false);
    binding.max_context_bytes = active_bytes;
    binding.candidate.context_tokens = 128;
    let limit = evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert_eq!(serde_json::to_value(limit).unwrap()["target"]["context"]["token_limit_stops"], 2);
    binding.candidate.context_tokens = 2048;
    binding.max_total_context_bytes = active_bytes;
    let calls = oracle.batches.len();
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    binding.max_total_context_bytes = active_bytes * 5;
    binding.candidate.max_total_positions = 1;
    assert!(evaluate_procedure_transfer(&mut oracle, &mut catalog, store.clone(), &binding, &exam, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    binding.candidate.max_total_positions = 15000;

    let cpu = evaluate_procedure_transfer(&mut ModelScorer { layout: &layout, params: &weights.params },
        &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    if let Ok(mut gpu) = InferEngine::new(&layout, &weights.params, 0, EVALUATION_SHARE) {
        let cuda = evaluate_procedure_transfer(&mut gpu, &mut catalog, store.clone(), &binding, &exam, 1).await.unwrap();
        let (cpu, cuda) = (serde_json::to_value(cpu).unwrap(), serde_json::to_value(cuda).unwrap());
        for condition in ["target", "control"] {
            assert_eq!(cpu[condition]["answers"]["classes"], cuda[condition]["answers"]["classes"]);
            assert_eq!(cpu[condition]["answers"]["generated_tokens"], cuda[condition]["answers"]["generated_tokens"]);
        }
        assert_eq!(cpu["offline"]["classes"], cuda["offline"]["classes"]);
        eprintln!("Procedure transfer fixture agreed on CPU and CUDA.");
    }
    let declare = ["declare-procedure-transfer", "--protocol", name];
    let score = ["score-procedure-transfer", "--protocol", name];
    assert!(!command(state, &declare, b"").status.success());
    private_json(&state.join("procedure-transfer-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare, b"");
    assert_eq!(success(state, &declare, b""), declaration);
    let exam_path = state.join("procedure-transfer-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    assert!(!command(state, &score, b"wrong checkpoint").status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 1);
    let before = catalog.status().await.unwrap();
    let scored = success(state, &score, &checkpoint);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-procedure-transfer");
    assert_eq!(statement["candidate"]["sha256"], binding.candidate.checkpoint_sha256.to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(statement["metrics"]["audit"]["verified_records"], 2);
    assert_eq!(statement["metrics"]["rules"]["matched_positive_prompts"], true);
    assert_eq!(catalog.status().await.unwrap(), before);
    assert_eq!(success(state, &score, b""), scored);
    let log = String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap();
    assert_eq!(log.lines().count(), 3);
    for secret in ["DCBA", "NALP", "reverse stream", "Rotate input symbols.", "unknown station code", "procedure_examiner"] {
        assert!(!log.contains(secret));
    }
    for entry in &exam.procedures {
        assert!(!log.contains(&entry.record.to_hex()) && !log.contains(&entry.manifest.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"], b"")).unwrap();
    let receipts = state.join("procedure-transfer-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()], b"");
    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    catalog.decide_rights(rights, RightsStatus::Withdrawn, "fixture rights changed", "fixture examiner").await.unwrap();
    assert!(!command(state, &score, &checkpoint).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 2);
}
