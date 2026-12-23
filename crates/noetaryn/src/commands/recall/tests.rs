// SPDX-License-Identifier: Apache-2.0
//! Native reviewed-memory routes and the normal frozen inference entry point.

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use clap::Parser;
use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, EpisodeApproval, MemoryApproval, ReviewStatus, Verification};
use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_cognition::procedure::{ProcedureRecord, PROCEDURE_FORMAT};
use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_cognition::semantic::{SemanticRecord, SEMANTIC_FORMAT};
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::model::{generate_greedy, Layout, ModelConfig, Steps, Workspace};
use noetaryn_learn::training::{checkpoint_bytes, TrainConfig, TrainState};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};
use serde_json::Value;

use super::args::{RecallArgs, RecallSource};
use super::command::run_io;
use super::prepare::{RecallContext, RetrievalTrace};

fn fixture_checkpoint(path: &Path, store: &LocalCas, bpe: &Bpe) -> (Vec<u8>, Layout, TrainState) {
    store.put_bytes(&bpe.spec_bytes()).unwrap();
    store.put_bytes(&bpe.merges_bytes()).unwrap();
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 2048, d_model: 16,
        n_layer: 1, n_head: 1, d_ff: 32, steps: Steps::Shared };
    let cfg = TrainConfig { model, seed: 3, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001,
        warmup_steps: 0, weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0,
        log_every: 1, eval_every: 1, checkpoint_every: 1, tokenizer: Some(bpe.digest()), micro_batch: None,
        validation_sequences: None, corpus: None, dialogue_base: None, dialogue_packing: None, replay_per_million: None };
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, cfg.seed);
    let bytes = checkpoint_bytes(&cfg, &layout, &state).unwrap();
    fs::write(path, &bytes).unwrap();
    (bytes, layout, state)
}

fn conversation(checkpoint: Digest, bpe: &Bpe, now: u64) -> Vec<u8> {
    let header = RecordHeader::new(checkpoint, bpe.digest(), 0, now - 10, 2048,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 1 }, Limits { max_new: 64, max_seconds: 1.0 }).unwrap();
    let turns = [
        RecordTurn::User { text: "fixture project schedule".into(), recorded_unix_ms: Some(now - 9) },
        RecordTurn::Assistant { text: "reviewed meeting observation".into(), tokens: 3, stop: Stop::EndOfTurn,
            recorded_unix_ms: Some(now - 8), seconds: 0.1 },
    ];
    let mut bytes = serde_json::to_vec(&header).unwrap();
    for turn in turns {
        bytes.push(b'\n');
        bytes.extend(serde_json::to_vec(&turn).unwrap());
    }
    bytes.push(b'\n');
    bytes
}

fn claim(source: MemorySource, now: u64, subject: &str, object: &str) -> SemanticRecord {
    SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1, subject: subject.into(), relation: "fixture relationship".into(),
        object: object.into(), context: "reviewed fixture scope".into(), observed_unix_ms: now - 5,
        valid_from_unix_ms: None, valid_until_unix_ms: None, sources: vec![source], supersedes: None }
}

fn approval(status: ReviewStatus, now: u64) -> MemoryApproval {
    MemoryApproval { reviewer: "fixture owner".into(), evidence: "explicit fixture review".into(), status, retain_until_unix_ms: now + 600_000 }
}

fn framed(bpe: &Bpe, text: &str) -> Vec<u32> {
    let mut prompt = vec![BOS, USER];
    bpe.encoder().text(text, &mut prompt);
    prompt.extend([END_OF_TURN, ASSISTANT]);
    prompt
}

fn args(path: &Path, source: RecallSource) -> RecallArgs {
    RecallArgs { checkpoint: path.join("checkpoint.safetensors"), cas: path.join("cas"), context_tokens: Some(2048),
        max_memory_bytes: 1 << 20, max_new: 8, max_seconds: 30.0, temperature: 0.0, top_p: 1.0, seed: 1, device: 0, source }
}

#[test]
fn normal_recall_routes_verified_records_and_rechecks_access() {
    let Some(cluster) = TestCluster::start() else { return; };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let store = Arc::new(LocalCas::init(root.join("cas"), CasOptions::default()).unwrap());
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let (bytes, layout, weights) = fixture_checkpoint(&root.join("checkpoint.safetensors"), &store, &bpe);
    let checkpoint_sha = Digest::of(&bytes);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let mut catalog = runtime.block_on(async {
        let mut catalog = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
        catalog.migrate().await.unwrap();
        catalog.client().batch_execute("CREATE ROLE memory_reader LOGIN;
            GRANT USAGE ON SCHEMA noetaryn TO memory_reader;
            GRANT SELECT ON ALL TABLES IN SCHEMA noetaryn TO memory_reader;").await.unwrap();
        catalog
    });
    let spec = noetaryn_catalog::ConnectionSpec::parse(&cluster.conninfo("noetaryn").replace("user=noetaryn_test", "user=memory_reader")).unwrap();
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_millis() as u64;
    let conversation = conversation(checkpoint_sha, &bpe, now);
    let (episode, first, first_info, second, second_info, procedure, procedure_info) = runtime.block_on(async {
        let object = store.put_bytes(&bytes).unwrap();
        let manifest = Manifest::new(ManifestKind::Checkpoint, vec![], vec![ObjectRef { role: "checkpoint.safetensors".into(),
            sha256: object.digest, bytes: object.bytes }], BTreeMap::new()).unwrap().encode().unwrap();
        catalog.publish(store.clone(), &manifest, Verification::Full, 2).await.unwrap();
        let path = root.join("episode.jsonl");
        fs::write(&path, &conversation).unwrap();
        let episode = catalog.register_episode(store.clone(), path, manifest.digest, EpisodeApproval { reviewer: "fixture owner".into(),
            evidence: "explicit generated episode review".into(), retain_until_unix_ms: now + 600_000 }, 4096, 2).await.unwrap().episode;
        let source = MemorySource { manifest: episode.manifest, object: episode.record };
        let first = claim(source, now, "project", "lab");
        // The second claim held until a moment ago.
        let second = SemanticRecord { valid_until_unix_ms: Some(now - 1), ..claim(source, now, "lab", "violet") };
        let path = root.join("claim.json");
        fs::write(&path, first.canonical_bytes().unwrap()).unwrap();
        let first_info = catalog.register_semantic(store.clone(), path.clone(), approval(ReviewStatus::Supported, now), 2).await.unwrap().claim;
        fs::write(&path, second.canonical_bytes().unwrap()).unwrap();
        let second_info = catalog.register_semantic(store.clone(), path, approval(ReviewStatus::Disputed, now), 2).await.unwrap().claim;
        let procedure = ProcedureRecord { format: PROCEDURE_FORMAT.into(), format_version: 1, task: "reverse sequence".into(),
            skill: "sequence reversal".into(), applicability: "nonempty sequences".into(), steps: vec!["Reverse the sequence".into()],
            expected_result: "reversed sequence".into(), observed_unix_ms: now - 3, sources: vec![source], supersedes: None };
        let path = root.join("procedure.json");
        fs::write(&path, procedure.canonical_bytes().unwrap()).unwrap();
        let procedure_info = catalog.register_procedure(store.clone(), path, approval(ReviewStatus::Uncertain, now), 2).await.unwrap().procedure;
        (episode, first, first_info, second, second_info, procedure, procedure_info)
    });
    let mut reader = runtime.block_on(Catalog::open_read_only(&spec)).unwrap();
    // The chat's memory holds both statements with their reviews, and retrieves
    // the second only while it held.
    let memory = runtime.block_on(crate::commands::chat::Memory::load(&mut reader, store.clone(), 4)).unwrap();
    let hits = memory.retrieve("fixture project lab", None, now as i64);
    assert_eq!(hits.len(), 1, "a statement whose validity ended is not retrieved");
    assert_eq!(memory.retrieve("fixture project lab", None, now as i64 - 2).len(), 2);
    assert_eq!((memory.index.len(), memory.exchanges.len()), (2, 1));
    assert_eq!(memory.recall("what was the project schedule").map(|e| (e.episode, e.assistant.as_str())), Some((episode.manifest, "reviewed meeting observation")));
    assert_eq!((hits[0].manifest, hits[0].status, hits[0].object.as_str()), (first_info.manifest, ReviewStatus::Supported, "lab"));
    let before = runtime.block_on(reader.status()).unwrap();
    let read_only: String = runtime.block_on(reader.client().query_one("SHOW transaction_read_only", &[])).unwrap().get(0);
    assert_eq!(read_only, "on");
    let question = "fixture project task?";
    let offline = framed(&bpe, question);
    let mut context = RecallContext { bpe: &bpe, capacity: 2048, max_new: 8, max_memory_bytes: 1 << 20, question };
    let episodic = || RecallSource::Episodic { query: Some("fixture project schedule".into()), scan_limit: 10, top: 1,
        max_scan_bytes: 1 << 20, max_line_bytes: 4096 };
    let semantic = || RecallSource::Semantic { concept: "project".into(), scan_limit: 10 };
    let associative = || RecallSource::Associative { concept: "project".into(), depth_limit: 2, scan_limit: 10 };
    let procedural = || RecallSource::Procedural { task: "reverse sequence".into(), scan_limit: 10 };
    let prepare = |context: &RecallContext<'_>, reader: &mut Catalog, source: RecallSource| {
        runtime.block_on(context.prepare(reader, store.clone(), &source)).unwrap()
    };
    let episodic_prepared = prepare(&context, &mut reader, episodic());
    let mut episode_prompt = vec![BOS, USER];
    bpe.encoder().text("fixture project schedule", &mut episode_prompt);
    episode_prompt.extend([END_OF_TURN, ASSISTANT]);
    bpe.encoder().text("reviewed meeting observation", &mut episode_prompt);
    episode_prompt.push(END_OF_TURN);
    episode_prompt.extend_from_slice(&offline[1..]);
    assert_eq!(episodic_prepared.prompt, episode_prompt);
    assert_eq!(episodic_prepared.context.included_bytes, conversation.len() as u64);
    assert_eq!(episodic_prepared.memory.len(), 1);
    let first_block = format!("Claim {} review=supported\n{}\n", first_info.manifest, String::from_utf8(first.canonical_bytes().unwrap()).unwrap());
    let second_block = format!("Claim {} review=disputed\n{}\n", second_info.manifest, String::from_utf8(second.canonical_bytes().unwrap()).unwrap());
    let semantic_prepared = prepare(&context, &mut reader, semantic());
    let semantic_prompt = framed(&bpe, &format!("Reviewed observations (human assessments):\n{first_block}Question:\n{question}"));
    assert_eq!(semantic_prepared.prompt, semantic_prompt);
    let associative_prepared = prepare(&context, &mut reader, associative());
    let associative_prompt = framed(&bpe, &format!("Reviewed observations (human assessments):\n{first_block}{second_block}Question:\n{question}"));
    assert_eq!(associative_prepared.prompt, associative_prompt);
    assert_eq!(associative_prepared.memory.len(), 2);
    let procedural_prepared = prepare(&context, &mut reader, procedural());
    let procedure_block = format!("Procedure {} review=uncertain\n{}\n", procedure_info.manifest, String::from_utf8(procedure.canonical_bytes().unwrap()).unwrap());
    let procedural_prompt = framed(&bpe, &format!("Reviewed procedures (human assessments):\n{procedure_block}Question:\n{question}"));
    assert_eq!(procedural_prepared.prompt, procedural_prompt);

    context.max_memory_bytes = 1;
    for source in [episodic(), semantic(), associative(), procedural()] {
        let capped = prepare(&context, &mut reader, source);
        assert_eq!(capped.prompt, offline);
        assert!(capped.context.byte_limit_reached && capped.memory.is_empty());
        assert_eq!(capped.context.considered_records, 0);
    }
    context.max_memory_bytes = 1 << 20;
    context.capacity = offline.len() + context.max_new + 6;
    for source in [episodic(), semantic(), associative(), procedural()] {
        let capped = prepare(&context, &mut reader, source);
        assert_eq!(capped.prompt, offline);
        assert!(capped.context.token_limit_reached && capped.memory.is_empty());
        assert!(capped.context.considered_bytes > 0);
    }
    context.capacity = 2048;
    let low_scan = RecallSource::Episodic { query: None, scan_limit: 10, top: 1, max_scan_bytes: 1, max_line_bytes: 4096 };
    let capped = prepare(&context, &mut reader, low_scan);
    assert!(matches!(capped.trace, RetrievalTrace::Episodic(ref result) if result.byte_limit_reached && result.scanned == 0));
    assert_eq!(capped.prompt, offline);
    let before_file = fs::read(root.join("checkpoint.safetensors")).unwrap();
    let invalid = RecallArgs { context_tokens: Some(8), ..args(root, semantic()) };
    assert!(run_io(&invalid, &spec, Cursor::new(question), Vec::new()).is_err());
    assert!(run_io(&args(root, semantic()), &spec, Cursor::new([0xff]), Vec::new()).is_err());
    assert!(run_io(&args(root, semantic()), &spec, Cursor::new("\n"), Vec::new()).is_err());
    let parsed = crate::Cli::try_parse_from(["noetaryn", "recall", "--checkpoint", "checkpoint", "--cas", "cas",
        "--max-new", "8", "procedural", "--task", "reverse sequence"]).unwrap();
    assert!(matches!(parsed.cmd, crate::Cmd::Recall(RecallArgs { max_new: 8, source: RecallSource::Procedural { .. }, .. })));
    if InferEngine::for_prompts(&layout, &weights.params, 0, 1).is_ok() {
        for (source, expected_prompt, manifest) in [(episodic(), &episode_prompt, episode.manifest),
            (semantic(), &semantic_prompt, first_info.manifest), (associative(), &associative_prompt, first_info.manifest),
            (procedural(), &procedural_prompt, procedure_info.manifest)] {
            let mut output = Vec::new();
            run_io(&args(root, source), &spec, Cursor::new(question), &mut output).unwrap();
            let report: Value = serde_json::from_slice(&output).unwrap();
            let cpu = generate_greedy(&layout, &weights.params, &mut Workspace::new(&layout.config), expected_prompt, 8, END_OF_TURN);
            let cut: Vec<_> = cpu.into_iter().take_while(|token| !(BOS..FIRST_MERGE).contains(token)).collect();
            assert_eq!(report["answer"]["text"], String::from_utf8_lossy(&bpe.decode(&cut).unwrap()).into_owned());
            assert_eq!(report["checkpoint_sha256"], checkpoint_sha.to_hex());
            assert_eq!(report["prompt_token_sha256"], Digest::of(&serde_json::to_vec(expected_prompt).unwrap()).to_hex());
            assert_eq!(report["included_memory"][0]["metadata"]["manifest"], manifest.to_hex());
            assert_eq!(report["prompt_tokens"], expected_prompt.len());
        }
        eprintln!("All four local memory routes decoded like the CPU oracle.");
    }
    assert_eq!(runtime.block_on(reader.status()).unwrap(), before);
    assert_eq!(fs::read(root.join("checkpoint.safetensors")).unwrap(), before_file);
    runtime.block_on(catalog.revoke_episode(&episode.manifest, "fixture owner", "source withdrawn")).unwrap();
    for prepared in [episodic_prepared, semantic_prepared, associative_prepared, procedural_prepared] {
        assert!(runtime.block_on(prepared.recheck(&mut reader)).is_err());
    }
    for source in [episodic(), semantic(), associative(), procedural()] {
        let inactive = prepare(&context, &mut reader, source);
        assert_eq!(inactive.prompt, offline);
        assert!(inactive.memory.is_empty());
    }
}
