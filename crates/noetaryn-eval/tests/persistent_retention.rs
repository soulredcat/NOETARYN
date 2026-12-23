// SPDX-License-Identifier: Apache-2.0
//! Matched persistent episodic growth and retention through native catalog snapshots.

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
use noetaryn_eval::memory::{evaluate_persistent_retention, CatalogMemoryBinding, CatalogMemoryRecord, PersistentRetentionBinding, PersistentRetentionExam,
    RetentionCatalog, RetentionCatalogs, FrozenContextSpec, MemoryProtocol, QueryClass, RetrievalQuery};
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
struct RetentionOracle<'a> {
    bpe: &'a Bpe,
    batches: Vec<Vec<Vec<u32>>>,
}

impl Scorer for RetentionOracle<'_> {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        unreachable!("recall uses generation only")
    }
    fn greedy(&mut self, _: &[Vec<u32>], _: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        unreachable!("recall requires the explicit conversation stop")
    }
}

impl WindowScorer for RetentionOracle<'_> {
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


struct FixtureSnapshot {
    catalog: Catalog,
    store: Arc<LocalCas>,
    records: Vec<CatalogMemoryRecord>,
}

impl FixtureSnapshot {
    fn reader(&self) -> RetentionCatalog<'_> {
        RetentionCatalog { catalog: &self.catalog, cas: self.store.clone() }
    }
}

async fn snapshot(cluster: &TestCluster, path: &Path, database: &str, checkpoint: &[u8], records: &[Vec<u8>],
    deadline: u64) -> FixtureSnapshot {
    private_dir(path);
    let cas_root = path.join("cas");
    let store = Arc::new(LocalCas::init(&cas_root, CasOptions::default()).unwrap());
    fs::set_permissions(&cas_root, fs::Permissions::from_mode(0o700)).unwrap();
    let mut catalog = Catalog::connect(&cluster.spec(database)).await.unwrap();
    catalog.migrate().await.unwrap();
    if database == "noetaryn" {
        catalog.client().batch_execute("CREATE ROLE retention_examiner LOGIN").await.unwrap();
    }
    catalog.client().batch_execute("GRANT USAGE ON SCHEMA noetaryn TO retention_examiner;
        GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO retention_examiner;").await.unwrap();
    let connection = cluster.conninfo(database).replace("user=noetaryn_test", "user=retention_examiner");
    private_file(&path.join("connection"), connection.as_bytes());
    let object = store.put_bytes(checkpoint).unwrap();
    let manifest = Manifest::new(ManifestKind::Checkpoint, vec![], vec![ObjectRef { role: "checkpoint.safetensors".into(),
        sha256: object.digest, bytes: object.bytes }], BTreeMap::new()).unwrap().encode().unwrap();
    catalog.publish(store.clone(), &manifest, Verification::Full, 2).await.unwrap();
    let mut inventory = Vec::new();
    for (i, bytes) in records.iter().enumerate() {
        let record = path.join(format!("episode-{i}.jsonl"));
        private_file(&record, bytes);
        let receipt = catalog.register_episode(store.clone(), record, manifest.digest, EpisodeApproval {
            reviewer: "fixture examiner".into(), evidence: "generated historical record review".into(), retain_until_unix_ms: deadline,
        }, 4096, 2).await.unwrap();
        inventory.push(CatalogMemoryRecord::from(&receipt.episode));
    }
    FixtureSnapshot { catalog, store, records: inventory }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn persistent_retention_measures_interference_with_matched_growth_and_sealed_access() {
    let Some(cluster) = TestCluster::start() else { return; };
    cluster.create_database("neutral");
    cluster.create_database("interference");
    let state_dir = tempfile::tempdir().unwrap();
    let state = state_dir.path();
    fs::set_permissions(state, fs::Permissions::from_mode(0o700)).unwrap();
    success(state, &["init"], b"");
    for dir in ["persistent-retention-protocols", "persistent-retention-exams", "catalog-memory-catalogs"] {
        private_dir(&state.join(dir));
    }
    let name = "retention-growth-fixture";
    let root = state.join("catalog-memory-catalogs").join(name);
    private_dir(&root);
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let (checkpoint, layout, weights) = fixture_candidate(&bpe);
    let candidate = Digest::of(&checkpoint);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let baseline_bytes = vec![authored_record(candidate, now - 1_000, "blue code note", "amber"),
        authored_record(candidate, now - 900, "garden shade note", "violet")];
    let neutral_record = authored_record(candidate, now - 300, "lamp lamp lamp rock rock rock", "wrong");
    let interfering_record = authored_record(candidate, now - 300, "blue blue blue code code code", "wrong");
    assert_eq!(neutral_record.len(), interfering_record.len());
    let mut neutral_bytes = baseline_bytes.clone();
    neutral_bytes.push(neutral_record);
    let mut interference_bytes = baseline_bytes.clone();
    interference_bytes.push(interfering_record);
    let mut baseline = snapshot(&cluster, &root.join("baseline"), "noetaryn", &checkpoint, &baseline_bytes, now + 600_000).await;
    let neutral = snapshot(&cluster, &root.join("neutral"), "neutral", &checkpoint, &neutral_bytes, now + 600_000).await;
    let interference = snapshot(&cluster, &root.join("interference"), "interference", &checkpoint, &interference_bytes, now + 600_000).await;
    let catalogs = RetentionCatalogs { baseline: baseline.reader(), neutral: neutral.reader(), interference: interference.reader() };
    let baseline_size = baseline.records.iter().map(|entry| entry.bytes).sum::<u64>();
    let growth_size = neutral.records.iter().map(|entry| entry.bytes).sum::<u64>();
    let scanned_bytes = 3 * (baseline_size + 2 * growth_size);
    let evidence_bytes = baseline_size + 2 * (growth_size - baseline_size);
    let mut binding = PersistentRetentionBinding { format: "noetaryn.persistent-retention-binding".into(), format_version: 1,
        catalog: CatalogMemoryBinding { format: "noetaryn.catalog-memory-binding".into(), format_version: 1,
            protocol: MemoryProtocol { format: "noetaryn.memory-protocol".into(), format_version: 1, name: name.into(),
                evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), scan_limit: 3, top: 1, minimum_queries_per_class: 1,
                max_total_scanned_bytes: growth_size * 3, minimum_direct_recall: 0.0, minimum_paraphrase_recall: 1.0,
                maximum_absent_hit_rate: 0.0, minimum_mrr_gain: 0.0 }, max_scan_bytes: growth_size },
        candidate: FrozenContextSpec { checkpoint_sha256: candidate, checkpoint_bytes: checkpoint.len() as u64,
            tokenizer: bpe.digest(), scoring: Scoring::Cpu, context_tokens: 128, max_answer_tokens: 8, max_total_positions: 2000 },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes(), max_total_scanned_bytes: scanned_bytes,
        max_evidence_bytes: evidence_bytes, max_history_bytes: growth_size, max_total_replay_bytes: growth_size * 9,
        minimum_observation_gap_ms: 500, minimum_added_records: 1, minimum_baseline_accuracy: 1.0, minimum_baseline_gain_over_offline: 1.0,
        minimum_neutral_accuracy: 1.0, minimum_interference_accuracy: 0.5, minimum_absent_accuracy: 1.0,
        minimum_neutral_retention: 1.0, minimum_interference_retention: 1.0, maximum_interference_drop: 0.0, minimum_distractor_hit_gain: 0.5,
    };
    let exam = PersistentRetentionExam { format: "noetaryn.persistent-retention-exam".into(), format_version: 1,
        baseline: baseline.records.clone(), neutral: neutral.records.clone(), interference: interference.records.clone(),
        queries: vec![
            RetrievalQuery { class: QueryClass::Direct, query: "blue code?".into(), relevant: BTreeSet::from([baseline.records[0].manifest]) },
            RetrievalQuery { class: QueryClass::Paraphrase, query: "garden shade?".into(), relevant: BTreeSet::from([baseline.records[1].manifest]) },
            RetrievalQuery { class: QueryClass::Absent, query: "unknown station location?".into(), relevant: BTreeSet::new() },
        ], answers: vec![vec!["amber".into()], vec!["violet".into()], vec!["Unknown".into()]] };
    let mut invalid = exam.clone();
    invalid.interference[2].bytes += 1;
    assert!(invalid.validate(&binding).is_err());
    let mut invalid = exam.clone();
    invalid.interference[2] = invalid.neutral[2].clone();
    assert!(invalid.validate(&binding).is_err());
    let mut invalid = exam.clone();
    invalid.queries[0].relevant.insert(exam.interference[2].manifest);
    assert!(invalid.validate(&binding).is_err());
    let mut oracle = RetentionOracle { bpe: &bpe, batches: vec![] };
    let rejected = evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.unwrap();
    assert!(!rejected.accepted);
    let result = serde_json::to_value(rejected).unwrap();
    assert_eq!(result["inventory"]["baseline_records"], 2);
    assert_eq!(result["inventory"]["audited_evidence_records"], 4);
    assert_eq!(result["inventory"]["audited_evidence_bytes"], evidence_bytes);
    assert!(result["inventory"]["added_positions_per_growth_catalog"].as_u64().unwrap() > 0);
    assert_eq!(result["inventory"]["neutral_minimum_observation_gap_ms"], 598);
    assert_eq!(result["neutral"]["scanned_bytes"], result["interference"]["scanned_bytes"]);
    assert_eq!(result["total_scanned_bytes"], scanned_bytes);
    assert_eq!(result["baseline"]["positive_accuracy"]["rate"], 1.0);
    assert_eq!(result["neutral"]["positive_accuracy"]["rate"], 1.0);
    assert_eq!(result["interference"]["positive_accuracy"]["rate"], 0.5);
    assert_eq!(result["interference"]["growth"]["positive_retrieval_hit"]["successes"], 1);
    assert_eq!(result["interference_from_baseline"]["positives"]["regressed"], 1);
    assert_eq!(result["interference_from_neutral"]["positives"]["accuracy_delta"], -0.5);
    assert_eq!(result["baseline_over_offline"]["positives"]["gained"], 2);
    assert_eq!(result["rules"]["interference_retention"], false);
    assert_eq!(result["rules"]["interference_drop"], false);
    assert_eq!(oracle.batches.len(), 4);
    assert_eq!(oracle.batches[0], oracle.batches[1]);
    assert_ne!(oracle.batches[0][0], oracle.batches[2][0]);
    assert_eq!(oracle.batches[0][1], oracle.batches[2][1]);
    assert!(oracle.batches[3].iter().all(|prompt| prompt.iter().filter(|&&token| token == USER).count() == 1));

    let calls = oracle.batches.len();
    let mut contaminated = exam.clone();
    contaminated.answers[0].push("wrong".into());
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &contaminated, 1).await.is_err());
    let mut missing = exam.clone();
    missing.answers[0] = vec!["turquoise".into()];
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &missing, 1).await.is_err());
    // Matched logical JSON bytes alone do not imply matched BPE work.
    let mut counts = ChunkCounts::default();
    for _ in 0..32 { counts.add("lamp rock lamp rock lamp rock"); }
    let different_bpe = fit(&counts, FIRST_MERGE + 4).unwrap();
    let mut neutral_tokens = Vec::new();
    let mut interfering_tokens = Vec::new();
    different_bpe.encoder().text("lamp lamp lamp rock rock rock", &mut neutral_tokens);
    different_bpe.encoder().text("blue blue blue code code code", &mut interfering_tokens);
    assert_ne!(neutral_tokens.len(), interfering_tokens.len());
    let old_tokenizer = binding.candidate.tokenizer;
    let old_spec = std::mem::replace(&mut binding.tokenizer_spec_json, String::from_utf8(different_bpe.spec_bytes()).unwrap());
    let old_merges = std::mem::replace(&mut binding.merges, different_bpe.merges_bytes());
    binding.candidate.tokenizer = different_bpe.digest();
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.candidate.tokenizer = old_tokenizer;
    binding.tokenizer_spec_json = old_spec;
    binding.merges = old_merges;
    binding.minimum_observation_gap_ms = 599;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.minimum_observation_gap_ms = 500;
    binding.max_evidence_bytes = evidence_bytes - 1;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.max_evidence_bytes = evidence_bytes;
    binding.max_total_scanned_bytes = scanned_bytes - 1;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.max_total_scanned_bytes = scanned_bytes;
    binding.catalog.protocol.scan_limit = 2;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.catalog.protocol.scan_limit = 3;
    binding.candidate.max_total_positions = 1;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.candidate.max_total_positions = 2000;
    binding.max_total_replay_bytes = binding.max_history_bytes;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.is_err());
    binding.max_total_replay_bytes = growth_size * 9;
    assert_eq!(oracle.batches.len(), calls);
    binding.minimum_interference_retention = 0.5;
    binding.maximum_interference_drop = 0.5;
    assert!(evaluate_persistent_retention(&mut oracle, &catalogs, &binding, &exam, 1).await.unwrap().accepted);
    let cpu = evaluate_persistent_retention(&mut ModelScorer { layout: &layout, params: &weights.params },
        &catalogs, &binding, &exam, 1).await.unwrap();
    if let Ok(mut gpu) = InferEngine::new(&layout, &weights.params, 0, EVALUATION_SHARE) {
        let cuda = evaluate_persistent_retention(&mut gpu, &catalogs, &binding, &exam, 1).await.unwrap();
        let (cpu, cuda) = (serde_json::to_value(cpu).unwrap(), serde_json::to_value(cuda).unwrap());
        for condition in ["baseline", "neutral", "interference"] {
            assert_eq!(cpu[condition]["answers"]["classes"], cuda[condition]["answers"]["classes"]);
            assert_eq!(cpu[condition]["answers"]["generated_tokens"], cuda[condition]["answers"]["generated_tokens"]);
        }
        assert_eq!(cpu["offline"]["classes"], cuda["offline"]["classes"]);
        eprintln!("Persistent retention fixture agreed on CPU and CUDA.");
    }
    let declare = ["declare-persistent-retention", "--protocol", name];
    let score = ["score-persistent-retention", "--protocol", name];
    assert!(!command(state, &declare, b"").status.success());
    private_json(&state.join("persistent-retention-protocols").join(format!("{name}.json")), &binding);
    let declaration = success(state, &declare, b"");
    assert_eq!(success(state, &declare, b""), declaration);
    let exam_path = state.join("persistent-retention-exams").join(format!("{name}.json"));
    private_json(&exam_path, &exam);
    assert!(!command(state, &score, b"wrong checkpoint").status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 1);
    let saved = [baseline.catalog.status().await.unwrap(), neutral.catalog.status().await.unwrap(), interference.catalog.status().await.unwrap()];
    let scored = success(state, &score, &checkpoint);
    let envelope: Value = serde_json::from_slice(&scored).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "score-persistent-retention");
    assert_eq!(statement["candidate"]["sha256"], candidate.to_hex());
    assert_eq!(statement["exam"]["sha256"], Digest::of(&fs::read(&exam_path).unwrap()).to_hex());
    assert_eq!(statement["metrics"]["inventory"]["audited_evidence_records"], 4);
    assert_eq!(statement["metrics"]["distractor_hit_gain"], 0.5);
    assert_eq!([baseline.catalog.status().await.unwrap(), neutral.catalog.status().await.unwrap(), interference.catalog.status().await.unwrap()], saved);
    assert_eq!(success(state, &score, b""), scored);
    let log = String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap();
    assert_eq!(log.lines().count(), 3);
    for secret in ["amber", "violet", "blue code?", "garden shade?", "retention_examiner", "blue blue blue code"] {
        assert!(!log.contains(secret));
    }
    for entry in exam.neutral.iter().chain(&exam.interference) {
        assert!(!log.contains(&entry.record.to_hex()) && !log.contains(&entry.manifest.to_hex()));
    }
    let signers = state.join("allowed-signers");
    fs::write(&signers, success(state, &["public-key"], b"")).unwrap();
    let receipts = state.join("persistent-retention-receipts.jsonl");
    fs::write(&receipts, &log).unwrap();
    success(state, &["verify", "--allowed-signers", signers.to_str().unwrap(), receipts.to_str().unwrap()], b"");
    let sealed = log.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(state.join("protocols").join(name).join("log.jsonl"), sealed).unwrap();
    baseline.catalog.revoke_episode(&exam.baseline[0].manifest, "fixture examiner", "withdraw prior evidence").await.unwrap();
    assert!(!command(state, &score, &checkpoint).status.success());
    assert_eq!(String::from_utf8(success(state, &["log", "--protocol", name], b"")).unwrap().lines().count(), 2);
}
