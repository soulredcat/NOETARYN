// SPDX-License-Identifier: Apache-2.0
//! A backbone run that mixes the subject branches of a published token
//! manifest, through the real command line on the CUDA engine: every
//! evaluation records every branch, the summary holds the exposure ledger,
//! a run stopped and resumed writes the same checkpoint as one that never
//! stopped, a decay branched from a stable checkpoint writes the same
//! checkpoint as the run planned with its length, a decay of a mixed run
//! onto its own mixture or selection carries or restarts the exposure
//! ledger, and `validate-corpus` scores the backbone on a whole branch.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_learn::backbone::{AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Hybrid, Objective, Recursion};
use noetaryn_learn::compute::cuda::backbone::BackboneStepper;
use noetaryn_learn::corpus::tokens::TOKENS_FORMAT;
use noetaryn_learn::model::Steps;
use noetaryn_learn::training::backbone::{BackboneTrainConfig, Cooldown, Schedule};
use noetaryn_learn::training::mixture::{MixtureConfig, MixtureRule, NodeShare};
use noetaryn_learn::training::TrainState;
use noetaryn_store::formats::tokenshard::TokenShardWriter;
use noetaryn_store::formats::tree::{store_chunks, TreeBuilder, TREE_FORMAT};
use noetaryn_store::{CasOptions, Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_tokenizer::bpe::{fit, ChunkCounts};
use serde_json::Value;

const SUBJECTS: [(&str, &str); 3] = [("physics", "the wave and the particle"), ("chemistry", "the carbon bond and the ester"), ("history", "the empire and the treaty")];

fn stored(cas: &LocalCas, role: &str, bytes: &[u8]) -> ObjectRef {
    let receipt = cas.put_bytes(bytes).unwrap();
    ObjectRef { role: role.into(), sha256: receipt.digest, bytes: receipt.bytes }
}

async fn approve(db: &mut Catalog, cas: &Arc<LocalCas>, object: Digest) {
    db.register_object(cas.clone(), object).await.unwrap();
    db.record_provenance(&ProvenanceRecord { object, source_id: "generated fixture".into(),
        acquired_at: std::time::UNIX_EPOCH, rights_status: RightsStatus::Approved,
        rights_evidence: "generated test only".into(), transform_version: "fixture".into(), reviewer: None,
    }).await.unwrap();
}

/// A published token manifest with one branch per subject, placed at
/// `form=article, subject=…, tier=top`; its digest and vocabulary.
async fn token_manifest(db: &mut Catalog, cas: &Arc<LocalCas>) -> (Digest, usize) {
    let mut counts = ChunkCounts::default();
    SUBJECTS.iter().for_each(|(_, words)| counts.add(words));
    let bpe = fit(&counts, 288).unwrap();
    let attributes = BTreeMap::from([("tokenizer".into(), bpe.digest().to_hex())]);
    let raw = stored(cas, "articles", b"generated source text");
    approve(db, cas, raw.sha256).await;
    let pool = Manifest::new(ManifestKind::Dataset, vec![], vec![raw], BTreeMap::new()).unwrap().encode().unwrap();
    db.publish(cas.clone(), &pool, Verification::Full, 2).await.unwrap();
    let tokenizer = Manifest::new(ManifestKind::Tokenizer, vec![pool.digest], vec![
        stored(cas, "spec", &bpe.spec_bytes()), stored(cas, "merges", &bpe.merges_bytes()),
    ], attributes.clone()).unwrap().encode().unwrap();
    for r in &tokenizer.manifest.object_references { approve(db, cas, r.sha256).await; }
    db.publish(cas.clone(), &tokenizer, Verification::Full, 2).await.unwrap();
    let (mut enc, mut tree, mut total) = (bpe.encoder(), TreeBuilder::new(), (0, 0));
    for (s, (subject, words)) in SUBJECTS.iter().enumerate() {
        let mut shard = TokenShardWriter::new(Vec::new(), bpe.digest(), bpe.vocab_size()).unwrap();
        let (docs, mut tokens) = (10 * (s as u64 + 1), 0);
        for i in 0..docs {
            let doc = enc.document(&format!("{} {i}.", words.repeat(i as usize % 4 + 1)));
            shard.push_document(&doc).unwrap();
            tokens += doc.len() as u64;
        }
        let path = ["form=article", &format!("subject={subject}"), "tier=top"].iter().map(|f| f.parse().unwrap()).collect();
        tree.place(path, stored(cas, "articles", &shard.finish().unwrap()), docs, tokens).unwrap();
        total = (total.0 + docs, total.1 + tokens);
    }
    let (tree, shards) = tree.finish().unwrap();
    let mut attributes = attributes;
    attributes.extend([
        ("format".to_string(), TOKENS_FORMAT.to_string()),
        ("documents".into(), total.0.to_string()),
        ("tokens".into(), total.1.to_string()),
        ("tree.format".into(), TREE_FORMAT.into()),
        ("tree.nodes".into(), tree.nodes().len().to_string()),
        ("tree.depth".into(), tree.depth().to_string()),
    ]);
    let leaves = store_chunks(cas.as_ref(), &tree).unwrap().into_iter().chain(shards).collect();
    let tokens = Manifest::new(ManifestKind::Tokens, vec![pool.digest, tokenizer.digest], leaves, attributes).unwrap().encode().unwrap();
    for r in &tokens.manifest.object_references { approve(db, cas, r.sha256).await; }
    db.publish(cas.clone(), &tokens, Verification::Full, 2).await.unwrap();
    (tokens.digest, bpe.vocab_size() as usize)
}

fn config(vocab: usize) -> BackboneTrainConfig {
    BackboneTrainConfig {
        backbone: BackboneConfig {
            vocab, ctx: 16, d_model: 16,
            prelude: "GA".parse().unwrap(), core: "AG".parse().unwrap(), coda: "G".parse().unwrap(),
            attention: AttentionShape { heads: 4, kv_heads: 2, head_dim: 4, window: 5, rope_base: 10_000.0 },
            delta: DeltaShape { heads: 2, key_dim: 4, value_dim: 6, conv: 3 },
            d_ff: 24,
            recursion: Recursion { inner: 1, outer: 2, halt_threshold: 0.5 },
            steps: Steps::Isolated,
        },
        optimizer: Hybrid::default(),
        objective: Objective { entropy: 0.1, deep_supervision: 0.3 },
        seed: 3, steps: 4, batch_sequences: 4, micro_batch: 2, lr: 3e-3, min_lr: 3e-4, warmup_steps: 1, schedule: Schedule::Cosine,
        log_every: 1, eval_every: 1, checkpoint_every: 1, tokenizer: None, corpus: None,
        mixture: Some(MixtureConfig { by: vec!["subject".into()], rule: MixtureRule::Progress { rate: 1.0, smoothing: 0.5, floor: 0.2 }, max_epochs: 50.0 }),
    }
}

fn train(pg: &str, cas: &Path, tokens: Digest, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_noetaryn-learn")).env("NOETARYN_PG", pg).arg("backbone-train")
        .args(["--tokens", &tokens.to_hex(), "--cas"]).arg(cas).arg("--out").arg(out).args(["--valid-per-million", "250000"])
        .args(extra).output().unwrap()
}

fn success(output: &Output) {
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mixed_run_records_its_branches_and_resumes_bitwise() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("cas");
    let cas = Arc::new(LocalCas::init(&root, CasOptions::default()).unwrap());
    let Some(cluster) = TestCluster::start() else { return };
    let mut db = Catalog::connect(&cluster.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let pg = cluster.conninfo("noetaryn");
    let (tokens, vocab) = token_manifest(&mut db, &cas).await;
    let cfg = config(vocab);
    let progress = cfg.mixture.clone();
    let layout = BackboneLayout::new(cfg.backbone.clone());
    let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
    if BackboneStepper::new(0, &layout, cfg.optimizer, cfg.objective, cfg.micro_batch, &state).is_err() {
        eprintln!("SKIPPED: no usable CUDA device");
        return;
    }
    let file = dir.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let config = ["--config", file.to_str().unwrap()];
    let (whole, split) = (dir.path().join("whole"), dir.path().join("split"));
    let done = train(&pg, &root, tokens, &whole, &config);
    success(&done);
    success(&train(&pg, &root, tokens, &split, &[&config[..], &["--stop-at", "2"]].concat()));
    success(&train(&pg, &root, tokens, &split, &["--resume"]));
    let checkpoint = |out: &Path| fs::read(out.join("checkpoint.safetensors")).unwrap();
    assert!(checkpoint(&whole) == checkpoint(&split), "the resumed run's checkpoint differs");

    let summary: Value = serde_json::from_slice(&done.stdout).unwrap();
    let names: Vec<&str> = summary["run"]["mixture_branches"].as_array().unwrap().iter().map(|b| b["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["subject=chemistry", "subject=history", "subject=physics"]);
    let ledger = summary["exposure"].as_array().unwrap();
    assert_eq!(ledger.iter().map(|e| e[1]["windows"].as_u64().unwrap()).sum::<u64>(), 16);
    let log = fs::read_to_string(whole.join("log.jsonl")).unwrap();
    let mixtures: Vec<Value> = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|e| e["event"] == "mixture").collect();
    assert_eq!(mixtures.len(), 4);
    let shares: f64 = mixtures[3]["branches"].as_array().unwrap().iter().map(|b| b["weight"].as_f64().unwrap()).sum();
    assert!((shares - 1.0).abs() < 1e-9 && mixtures[3]["branches"][0]["valid"]["bits_per_byte"].is_f64());
    let unmixed = BackboneTrainConfig { mixture: None, ..cfg };
    fs::write(&file, serde_json::to_vec(&unmixed).unwrap()).unwrap();
    let plain = dir.path().join("plain");
    success(&train(&pg, &root, tokens, &plain, &config));
    assert!(!fs::read_to_string(plain.join("log.jsonl")).unwrap().contains("\"mixture\""), "a run without a mixture samples one stream");

    // A decay branched from a stable checkpoint of a warmup-stable-decay
    // run is the run planned with the branch's length.
    let stable = BackboneTrainConfig { steps: 6, schedule: Schedule::Wsd { decay_steps: 2, cooldown: Cooldown::OneMinusSqrt }, ..unmixed.clone() };
    let planned = BackboneTrainConfig { steps: 5, ..stable.clone() };
    let (long, branched, straight) = (dir.path().join("long"), dir.path().join("branched"), dir.path().join("straight"));
    fs::write(&file, serde_json::to_vec(&stable).unwrap()).unwrap();
    success(&train(&pg, &root, tokens, &long, &[&config[..], &["--stop-at", "3"]].concat()));
    let parent = long.join("checkpoint.safetensors");
    let from = ["--branch-from", parent.to_str().unwrap(), "--decay-steps", "2"];
    let decayed = train(&pg, &root, tokens, &branched, &from);
    success(&decayed);
    fs::write(&file, serde_json::to_vec(&planned).unwrap()).unwrap();
    success(&train(&pg, &root, tokens, &straight, &config));
    assert!(checkpoint(&branched) == checkpoint(&straight), "the branch differs from the run planned with its length");
    let record: Value = serde_json::from_slice(&decayed.stdout).unwrap();
    assert_eq!(record["run"]["branched_from"]["step"], 3);
    assert!(!train(&pg, &root, tokens, &branched, &from).status.success(), "a branch into a directory that holds a run");

    // A decay of a mixed run onto a mixture of its own carries the parent's
    // exposure ledger; onto a selection of its own it starts a new one.
    let mixed = BackboneTrainConfig { mixture: progress, ..stable.clone() };
    let (mixed_long, onto, narrowed) = (dir.path().join("mixed-long"), dir.path().join("onto"), dir.path().join("narrowed"));
    fs::write(&file, serde_json::to_vec(&mixed).unwrap()).unwrap();
    success(&train(&pg, &root, tokens, &mixed_long, &[&config[..], &["--stop-at", "3"]].concat()));
    let own = dir.path().join("decay-mixture.json");
    let history = MixtureRule::Weighted { shares: vec![NodeShare { node: "subject=history".into(), share: 0.5 }] };
    fs::write(&own, serde_json::to_vec(&MixtureConfig { by: vec!["subject".into()], rule: history, max_epochs: 50.0 }).unwrap()).unwrap();
    let mixed_parent = mixed_long.join("checkpoint.safetensors");
    let from_mixed = ["--branch-from", mixed_parent.to_str().unwrap(), "--decay-steps", "2"];
    let carried = train(&pg, &root, tokens, &onto, &[&from_mixed[..], &["--mixture", own.to_str().unwrap()]].concat());
    success(&carried);
    let record: Value = serde_json::from_slice(&carried.stdout).unwrap();
    assert_eq!(record["run"]["branched_from"]["mixture"], "carried");
    let windows = |r: &Value| r["exposure"].as_array().unwrap().iter().map(|e| e[1]["windows"].as_u64().unwrap()).sum::<u64>();
    assert_eq!(windows(&record), 20, "12 windows of the parent and 8 of the decay");
    let log = fs::read_to_string(onto.join("log.jsonl")).unwrap();
    let weights: Vec<f64> = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|e| e["event"] == "mixture").map(|e| e["branches"][1]["weight"].as_f64().unwrap()).collect();
    assert!(!weights.is_empty() && weights.iter().all(|w| (w - 0.5).abs() < 1e-9), "{weights:?}");
    let renewed = train(&pg, &root, tokens, &narrowed, &[&from_mixed[..], &["--select", "subject=chemistry,physics"]].concat());
    success(&renewed);
    let record: Value = serde_json::from_slice(&renewed.stdout).unwrap();
    assert_eq!((&record["run"]["branched_from"]["mixture"], windows(&record)), (&Value::from("new"), 8));
    assert_eq!(record["run"]["mixture_branches"].as_array().unwrap().len(), 2);

    // A comparison's decision set: every document of one branch, scored by
    // the backbone on the device under its exit rule.
    let branch = format!("subject={}", SUBJECTS[0].0);
    let scored = Command::new(env!("CARGO_BIN_EXE_noetaryn-learn")).env("NOETARYN_PG", &pg).arg("validate-corpus").arg("--cas").arg(&root)
        .arg("--checkpoint").arg(whole.join("checkpoint.safetensors"))
        .args(["--tokens", &tokens.to_hex(), "--valid-per-million", "1000000", "--select", &branch]).output().unwrap();
    success(&scored);
    let report: Value = serde_json::from_slice(&scored.stdout).unwrap();
    assert!(report["family"] == "backbone" && report["metrics"]["documents"] == 10 && report["metrics"]["bits_per_byte"].as_f64().unwrap() > 0.0, "{report}");
}
