// SPDX-License-Identifier: Apache-2.0
//! Fine-tuning from a local checkpoint through the real command line, with
//! a fixture token manifest and bitwise-identical checkpoint recovery.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};

use noetaryn_learn::compute::cuda::mixed::MixedEngine;
use noetaryn_learn::corpus::tokens::TOKENS_FORMAT;
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::{load_checkpoint, save_checkpoint, CorpusInput, DialoguePacking, TrainConfig, TrainState};
use noetaryn_store::formats::tokenshard::TokenShardWriter;
use noetaryn_store::formats::tree::{store_chunks, TreeBuilder, TREE_FORMAT};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_tokenizer::bpe::{fit, ChunkCounts, Role};

fn stored(cas: &LocalCas, role: &str, bytes: &[u8]) -> ObjectRef {
    let receipt = cas.put_bytes(bytes).unwrap();
    ObjectRef { role: role.into(), sha256: receipt.digest, bytes: receipt.bytes }
}

async fn approve(db: &mut Catalog, cas: &Arc<LocalCas>, object: Digest) -> i64 {
    db.register_object(cas.clone(), object).await.unwrap();
    db.record_provenance(&ProvenanceRecord { object, source_id: "generated fixture".into(),
        acquired_at: std::time::UNIX_EPOCH, rights_status: RightsStatus::Approved,
        rights_evidence: "generated test only".into(), transform_version: "fixture".into(), reviewer: None,
    }).await.unwrap()
}

async fn token_manifest(db: &mut Catalog, cas: &Arc<LocalCas>) -> (Digest, Digest, usize, i64) {
    let mut counts = ChunkCounts::default();
    counts.add("Test conversation. A question and an answer with many words.");
    let bpe = fit(&counts, 288).unwrap();
    let attributes = BTreeMap::from([("tokenizer".into(), bpe.digest().to_hex())]);
    let raw = stored(cas, "dialogues", b"generated source text");
    let provenance = approve(db, cas, raw.sha256).await;
    let pool = Manifest::new(ManifestKind::Dataset, vec![], vec![raw], BTreeMap::new()).unwrap().encode().unwrap();
    db.publish(cas.clone(), &pool, Verification::Full, 2).await.unwrap();
    let tokenizer = Manifest::new(ManifestKind::Tokenizer, vec![pool.digest], vec![
        stored(cas, "spec", &bpe.spec_bytes()), stored(cas, "merges", &bpe.merges_bytes()),
    ], attributes.clone()).unwrap().encode().unwrap();
    for r in &tokenizer.manifest.object_references { approve(db, cas, r.sha256).await; }
    db.publish(cas.clone(), &tokenizer, Verification::Full, 2).await.unwrap();
    let parent = tokenizer.digest;
    let mut enc = bpe.encoder();
    let mut shard = TokenShardWriter::new(Vec::new(), bpe.digest(), bpe.vocab_size()).unwrap();
    let mut count = 0;
    for i in 0..40 {
        let answer = format!("{} {i}.", "An answer".repeat(i % 8 + 1));
        let tokens = enc.dialogue([(Role::User, "A question."), (Role::Assistant, answer.as_str())]);
        shard.push_document(&tokens).unwrap();
        count += tokens.len() as u64;
    }
    let mut tree = TreeBuilder::new();
    let path = ["form=dialogue", "kind=generated"].iter().map(|f| f.parse().unwrap()).collect();
    tree.place(path, stored(cas, "dialogues", &shard.finish().unwrap()), 40, count).unwrap();
    let (tree, shards) = tree.finish().unwrap();
    let mut attributes = attributes;
    attributes.extend([
        ("format".to_string(), TOKENS_FORMAT.to_string()),
        ("documents".into(), "40".into()),
        ("tokens".into(), count.to_string()),
        ("tree.format".into(), TREE_FORMAT.into()),
        ("tree.nodes".into(), tree.nodes().len().to_string()),
        ("tree.depth".into(), tree.depth().to_string()),
    ]);
    let leaves = store_chunks(cas.as_ref(), &tree).unwrap().into_iter().chain(shards).collect();
    let tokens = Manifest::new(ManifestKind::Tokens, vec![pool.digest, parent], leaves, attributes).unwrap().encode().unwrap();
    for r in &tokens.manifest.object_references { approve(db, cas, r.sha256).await; }
    db.publish(cas.clone(), &tokens, Verification::Full, 2).await.unwrap();
    (tokens.digest, bpe.digest(), bpe.vocab_size() as usize, provenance)
}

fn trained_fixture(tokens: Digest, identity: Digest, vocab: usize) -> (TrainConfig, Layout, TrainState) {
    let cfg = TrainConfig {
        model: ModelConfig { vocab, ctx: 32, d_model: 32, n_layer: 1, n_head: 1, d_ff: 64, steps: Steps::Shared },
        seed: 4, steps: 1, batch_sequences: 2, lr: 0.001, min_lr: 0.0001, warmup_steps: 0,
        weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0,
        log_every: 1, eval_every: 0, checkpoint_every: 1, tokenizer: Some(identity), micro_batch: Some(1), validation_sequences: None,
        corpus: Some(CorpusInput { token_manifest: tokens, selection: Default::default(), valid_per_million: 500_000 }), dialogue_base: None, dialogue_packing: None, replay_per_million: None,
    };
    let layout = Layout::new(cfg.model);
    let mut state = TrainState::fresh(&layout, cfg.seed);
    state.step = 1;
    state.m.fill(0.5);
    state.v.fill(0.25);
    (cfg, layout, state)
}

fn train(pg: &str, root: &Path, digest: Digest, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_noetaryn-learn")).env("NOETARYN_PG", pg).args(["train", "--tokens", &digest.to_hex(), "--cas"])
        .arg(root).args(["--out"]).arg(out)
        .args(["--steps", "4", "--batch", "2", "--micro-batch", "1", "--warmup", "1", "--log-every", "1", "--eval-every", "0", "--checkpoint-every", "1", "--valid-per-million", "500000"])
        .args(extra).output().unwrap()
}

fn success(output: Output) {
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

fn checkpoint(out: &Path) -> PathBuf {
    out.join("checkpoint.safetensors")
}

fn validate(pg: &str, cas: &Path, checkpoint: &Path, assistant_only: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_noetaryn-learn"));
    command.env("NOETARYN_PG", pg).arg("validate-corpus").arg("--cas").arg(cas)
        .arg("--checkpoint").arg(checkpoint);
    if assistant_only { command.arg("--assistant-only"); }
    command.output().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dialogue_training_uses_the_base_and_resumes_bitwise() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cas");
    let cas = Arc::new(LocalCas::init(&root, CasOptions::default()).unwrap());
    let Some(cluster) = TestCluster::start() else { return };
    let mut db = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let pg = cluster.conninfo("noetaryn");
    let (tokens, identity, vocab, provenance) = token_manifest(&mut db, &cas).await;
    assert!(db.manifest_admitted(&tokens).await.unwrap());
    let (cfg, layout, state) = trained_fixture(tokens, identity, vocab);
    let Ok(engine) = MixedEngine::build(&layout, (2, Some(1)), &state, 0) else {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    };
    drop(engine);
    let base = dir.path().join("base.safetensors");
    let base_digest = save_checkpoint(&base, &cfg, &layout, &state).unwrap();
    let baseline = validate(&pg, &root, &base, true);
    assert!(baseline.status.success(), "{}", String::from_utf8_lossy(&baseline.stderr));
    let baseline: serde_json::Value = serde_json::from_slice(&baseline.stdout).unwrap();
    assert_eq!(baseline["checkpoint_sha256"], base_digest);
    assert!(baseline["metrics"]["bits_per_byte"].as_f64().unwrap().is_finite());
    let full = dir.path().join("full");
    let resumed = dir.path().join("resumed");
    let base_path = base.to_str().unwrap();
    success(train(&pg, &root, tokens, &full, &["--assistant-only", "--init-from", base_path]));
    success(train(&pg, &root, tokens, &resumed, &["--assistant-only", "--init-from", base_path, "--stop-at", "2"]));
    let part = load_checkpoint(&fs::read(checkpoint(&resumed)).unwrap()).unwrap();
    assert_eq!(part.state.step, 2);
    assert_eq!(part.config.model, cfg.model);
    assert_eq!(part.config.dialogue_base.unwrap().to_hex(), base_digest);
    assert_eq!(part.config.corpus.as_ref().unwrap().token_manifest, tokens);
    assert_eq!(part.config.corpus.as_ref().unwrap().valid_per_million, 500_000);
    assert!(part.state.params != state.params, "fine-tuning did not update base parameters");
    assert!(part.state.m.iter().all(|v| v.abs() < 0.5), "base optimizer moments were reset");
    assert!(!train(&pg, &root, Digest::of(b"another manifest"), &resumed, &["--resume"]).status.success());
    success(train(&pg, &root, tokens, &resumed, &["--resume"]));
    assert!(fs::read(checkpoint(&full)).unwrap() == fs::read(checkpoint(&resumed)).unwrap(), "resumed dialogue checkpoint differs");
    let packed = dir.path().join("packed");
    let packed_resume = dir.path().join("packed-resume");
    success(train(&pg, &root, tokens, &packed, &["--assistant-only", "--pack-dialogue", "--init-from", base_path]));
    success(train(&pg, &root, tokens, &packed_resume, &["--assistant-only", "--pack-dialogue", "--init-from", base_path, "--stop-at", "2"]));
    let mid = load_checkpoint(&fs::read(checkpoint(&packed_resume)).unwrap()).unwrap();
    assert_eq!(mid.config.dialogue_packing, Some(DialoguePacking::BestFitV1));
    success(train(&pg, &root, tokens, &packed_resume, &["--resume"]));
    assert_eq!(fs::read(checkpoint(&packed)).unwrap(), fs::read(checkpoint(&packed_resume)).unwrap(), "packed dialogue resume differs");
    let scored = validate(&pg, &root, &checkpoint(&packed), true);
    assert!(scored.status.success(), "{}", String::from_utf8_lossy(&scored.stderr));
    let scored: serde_json::Value = serde_json::from_slice(&scored.stdout).unwrap();
    assert_eq!(scored["metrics"]["documents"], baseline["metrics"]["documents"]);
    assert_eq!(scored["metrics"]["bytes"], baseline["metrics"]["bytes"]);
    assert!(scored["metrics"]["bits_per_byte"].as_f64().unwrap().is_finite());
    success(validate(&pg, &root, &checkpoint(&packed), false));
    assert_eq!(Digest::of(&fs::read(&base).unwrap()).to_hex(), base_digest);
    db.decide_rights(provenance, RightsStatus::Withdrawn, "fixture withdrawal", "fixture").await.unwrap();
    assert!(!validate(&pg, &root, &base, true).status.success());
    let denied = train(&pg, &root, tokens, &resumed, &["--resume"]);
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("not currently admitted"));
    assert!(fs::read(checkpoint(&full)).unwrap() == fs::read(checkpoint(&resumed)).unwrap());
}
