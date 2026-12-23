// SPDX-License-Identifier: Apache-2.0
//! End-to-end generated catalog recall with a frozen decoder.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, EpisodeApproval, Verification};
use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_eval::memory::{evaluate_catalog_recall, CatalogMemoryBinding, CatalogMemoryExam, CatalogMemoryRecord,
    CatalogRecallBinding, CatalogRecallExam, FrozenContextSpec, MemoryProtocol, QueryClass, RetrievalQuery};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::{ModelScorer, Scorer};
use noetaryn_learn::evaluation::windows::{Window, WindowScorer};
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::{checkpoint_bytes, TrainConfig, TrainState};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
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

fn authored_record(checkpoint: Digest, created: u64, question: &str, answer: &str) -> Vec<u8> {
    let header = RecordHeader::new(checkpoint, Digest::of(b"fixture tokenizer"), 1, created, 128,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 1 }, Limits { max_new: 32, max_seconds: 1.0 }).unwrap();
    let turns = [
        RecordTurn::User { text: question.into(), recorded_unix_ms: Some(created + 1) },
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

fn fixture_candidate(bpe: &Bpe) -> (Vec<u8>, Layout, TrainState) {
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 128, d_model: 32,
        n_layer: 1, n_head: 1, d_ff: 64, steps: Steps::Shared };
    let cfg = TrainConfig { model, seed: 1, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001,
        warmup_steps: 0, weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0,
        log_every: 1, eval_every: 1, checkpoint_every: 1, tokenizer: Some(bpe.digest()), micro_batch: None,
        validation_sequences: None, corpus: None, dialogue_base: None, dialogue_packing: None, replay_per_million: None };
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, cfg.seed);
    (checkpoint_bytes(&cfg, &layout, &state).unwrap(), layout, state)
}

/// A test oracle verifies prompt assembly and scoring independently from
/// the neural checkpoint, which is also evaluated through the real engines.
struct RecallOracle<'a> {
    bpe: &'a Bpe,
    batches: Vec<Vec<Vec<u32>>>,
}

impl Scorer for RecallOracle<'_> {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("recall uses generation only")
    }
    fn greedy(&mut self, _: &[Vec<u32>], _: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        unreachable!("recall requires the explicit conversation stop")
    }
}

impl WindowScorer for RecallOracle<'_> {
    fn window_bits(&mut self, _: &[Vec<u32>], _: &[Vec<Window>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("recall uses generation only")
    }
    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, _: usize) -> io::Result<Vec<Vec<u32>>> {
        assert_eq!(stop, END_OF_TURN);
        self.batches.push(prompts.to_vec());
        Ok(prompts.iter().map(|prompt| {
            assert_eq!((prompt.first(), prompt.last()), (Some(&BOS), Some(&ASSISTANT)));
            assert_eq!(prompt.iter().filter(|&&token| token == BOS).count(), 1);
            let last_user = prompt.iter().rposition(|&token| token == USER).unwrap();
            let history = String::from_utf8(self.bpe.decode(&prompt[..last_user]).unwrap()).unwrap();
            let query = String::from_utf8(self.bpe.decode(&prompt[last_user..]).unwrap()).unwrap();
            let reply = if query.contains("blue") && history.contains("amber") { "amber" }
                else if query.contains("garden") && history.contains("violet") { "violet" }
                else if query.contains("station") { "Unknown" } else { "wrong" };
            let mut ids = Vec::new();
            self.bpe.encoder().text(reply, &mut ids);
            assert!(ids.len() <= max_new);
            ids
        }).collect())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frozen_catalog_recall_assembles_ranked_histories_and_signs_only_aggregates() {
    let Some(cluster) = TestCluster::start() else { return; };
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"], b"");
    for dir in ["catalog-recall-protocols", "catalog-recall-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "catalog-recall-fixture";
    let private_catalog = state.join("catalog-memory-catalogs").join(name);
    private_dir(&private_catalog);
    let cas_root = private_catalog.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    catalog.migrate().await.unwrap();
    catalog.client().batch_execute("CREATE ROLE recall_examiner LOGIN;
        GRANT USAGE ON SCHEMA noetaryn TO recall_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO recall_examiner;").await.unwrap();
    let connection = cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=recall_examiner");
    private_file(&private_catalog.join("connection"), connection.as_bytes());
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let (checkpoint, layout, weights) = fixture_candidate(&bpe);
    let weight_object = store.put_bytes(&checkpoint).unwrap();
    let manifest = Manifest::new(ManifestKind::Checkpoint, vec![], vec![ObjectRef {
        role: "checkpoint.safetensors".into(), sha256: weight_object.digest, bytes: weight_object.bytes,
    }], BTreeMap::new()).unwrap().encode().unwrap();
    catalog.publish(store.clone(), &manifest, Verification::Full, 2).await.unwrap();

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let mut records = Vec::new();
    let pairs = [("cafeteria schedule", "coffee"), ("parking schedule", "closed"),
        ("blue code note", "amber"), ("garden shade note", "violet"), ("river crossing", "stone")];
    for (i, (question, answer)) in pairs.into_iter().enumerate() {
        let bytes = authored_record(weight_object.digest, now - 1000 + 10 * i as u64, question, answer);
        let path = state.join(format!("fixture-{i}.jsonl"));
        private_file(&path, &bytes);
        let receipt = catalog.register_episode(store.clone(), path, manifest.digest, EpisodeApproval {
            reviewer: "fixture examiner".into(), evidence: "generated independent record".into(),
            retain_until_unix_ms: now + 600_000,
        }, 4096, 2).await.unwrap();
        records.push(CatalogMemoryRecord::from(&receipt.episode));
    }
    let scan_bytes = records[..4].iter().map(|entry| entry.bytes).sum::<u64>();
    let mut binding = CatalogRecallBinding {
        format: "noetaryn.catalog-recall-binding".into(), format_version: 1,
        catalog: CatalogMemoryBinding { format: "noetaryn.catalog-memory-binding".into(), format_version: 1,
            protocol: MemoryProtocol { format: "noetaryn.memory-protocol".into(), format_version: 1, name: name.into(),
                evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 5, top: 2,
                minimum_queries_per_class: 1, max_total_scanned_bytes: scan_bytes * 3,
                minimum_direct_recall: 1.0, minimum_paraphrase_recall: 1.0,
                maximum_absent_hit_rate: 0.0, minimum_mrr_gain: 0.0 },
            max_scan_bytes: scan_bytes },
        candidate: FrozenContextSpec { checkpoint_sha256: Digest::of(&checkpoint), checkpoint_bytes: checkpoint.len() as u64,
            tokenizer: bpe.digest(), scoring: Scoring::Cpu, context_tokens: 128, max_answer_tokens: 8, max_total_positions: 2000 },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes(),
        max_history_bytes: scan_bytes, max_total_replay_bytes: scan_bytes * 6,
        minimum_direct_accuracy: 1.0, minimum_paraphrase_accuracy: 1.0,
        minimum_absent_accuracy: 1.0, minimum_positive_gain: 1.0,
    };
    let exam = CatalogRecallExam { format: "noetaryn.catalog-recall-exam".into(), format_version: 1,
        retrieval: CatalogMemoryExam { format: "noetaryn.catalog-memory-exam".into(), format_version: 1,
            records: records.clone(), queries: vec![
                RetrievalQuery { class: QueryClass::Direct, query: "blue code note?".into(), relevant: BTreeSet::from([records[2].manifest]) },
                RetrievalQuery { class: QueryClass::Paraphrase, query: "garden shade note?".into(), relevant: BTreeSet::from([records[3].manifest]) },
                RetrievalQuery { class: QueryClass::Absent, query: "unknown station location?".into(), relevant: BTreeSet::new() },
            ] },
        answers: vec![vec!["amber".into()], vec!["violet".into()], vec!["Unknown".into()]],
    };
    let mut oracle = RecallOracle { bpe: &bpe, batches: vec![] };
    let result = evaluate_catalog_recall(&mut oracle, &catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(result.accepted);
    let report = serde_json::to_value(result).unwrap();
    assert_eq!(report["ranking"]["metrics"]["available_records"], 4);
    assert_eq!(report["retrieved"]["context"]["records_included"], 4);
    assert_eq!(report["retrieved"]["context"]["relevant_context"]["direct"]["successes"], 1);
    assert_eq!(report["observation_order"]["context"]["relevant_context"]["direct"]["successes"], 0);
    assert_eq!(report["positive_improved_over_control"], 2);
    assert_eq!(oracle.batches.len(), 3);
    for prompt in &oracle.batches[0][..2] {
        assert_eq!(prompt.iter().filter(|&&token| token == USER).count(), 3);
    }
    assert!(oracle.batches[2].iter().all(|prompt| prompt.iter().filter(|&&token| token == USER).count() == 1));

    let history_limit = binding.max_history_bytes;
    binding.max_history_bytes = 1;
    let empty = evaluate_catalog_recall(&mut oracle, &catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    let empty = serde_json::to_value(empty).unwrap();
    assert_eq!(empty["retrieved"]["context"]["records_read"], 0);
    assert_eq!(empty["retrieved"]["context"]["byte_limit_stops"], 2);
    assert_eq!(empty["retrieved"]["answers"]["classes"]["direct"]["successes"], 0);
    binding.max_history_bytes = history_limit;
    binding.candidate.context_tokens = 60;
    let limited = evaluate_catalog_recall(&mut oracle, &catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    assert!(serde_json::to_value(limited).unwrap()["retrieved"]["context"]["token_limit_stops"].as_u64().unwrap() > 0);
    binding.candidate.context_tokens = 128;
    let replay_limit = binding.max_total_replay_bytes;
    binding.max_total_replay_bytes = binding.max_history_bytes;
    let calls = oracle.batches.len();
    assert!(evaluate_catalog_recall(&mut oracle, &catalog, store.clone(), &binding, &exam, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    binding.max_total_replay_bytes = replay_limit;
    binding.candidate.max_total_positions = 1;
    assert!(evaluate_catalog_recall(&mut oracle, &catalog, store.clone(), &binding, &exam, 1).await.is_err());
    assert_eq!(oracle.batches.len(), calls);
    binding.candidate.max_total_positions = 2000;

    let cpu = evaluate_catalog_recall(&mut ModelScorer { layout: &layout, params: &weights.params },
        &catalog, store.clone(), &binding, &exam, 1).await.unwrap();
    if let Ok(mut gpu) = InferEngine::new(&layout, &weights.params, 0, EVALUATION_SHARE) {
        let cuda = evaluate_catalog_recall(&mut gpu, &catalog, store.clone(), &binding, &exam, 1).await.unwrap();
        let (cpu, cuda) = (serde_json::to_value(cpu).unwrap(), serde_json::to_value(cuda).unwrap());
        for condition in ["retrieved", "observation_order"] {
            assert_eq!(cpu[condition]["answers"]["classes"], cuda[condition]["answers"]["classes"]);
            assert_eq!(cpu[condition]["answers"]["generated_tokens"], cuda[condition]["answers"]["generated_tokens"]);
        }
        assert_eq!(cpu["offline"]["classes"], cuda["offline"]["classes"]);
        eprintln!("Catalog recall fixture agreed on CPU and CUDA.");
    }

    let declare = ["declare-catalog-recall", "--protocol", name];
    let score = ["score-catalog-recall", "--protocol", name];
    assert!(!command(state, &declare, b"").status.success());
    private_json(&state.join("catalog-recall-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare, b"");
    assert_eq!(success(state, &declare, b""), declaration);
    let exam_path = state.join("catalog-recall-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    assert!(!command(state, &score, b"wrong checkpoint").status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 1);
    let before = catalog.status().await.unwrap();
    let scored = success(state, &score, &checkpoint);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-catalog-recall");
    assert_eq!(statement["candidate"]["sha256"], binding.candidate.checkpoint_sha256.to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(statement["metrics"]["ranking"]["metrics"]["accepted"], true);
    assert_eq!(statement["metrics"]["retrieved"]["context"]["records_included"], 4);
    assert_eq!(statement["metrics"]["positive_trials"], 2);
    let after = catalog.status().await.unwrap();
    assert_eq!((before.objects, before.object_bytes, before.manifests, before.publications),
        (after.objects, after.object_bytes, after.manifests, after.publications));
    assert_eq!(success(state, &score, b""), scored);
    let log = String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap();
    assert_eq!(log.lines().count(), 3);
    for secret in ["amber", "violet", "garden shade note?", "unknown station location?", "recall_examiner"] {
        assert!(!log.contains(secret));
    }
    for record in records {
        assert!(!log.contains(&record.record.to_hex()));
        assert!(!log.contains(&record.manifest.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"], b"")).unwrap();
    let receipts = state.join("recall-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()], b"");

    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    catalog.revoke_episode(&exam.retrieval.records[2].manifest, "fixture examiner", "withdraw relevant episode").await.unwrap();
    assert!(!command(state, &score, &checkpoint).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 2);
}
