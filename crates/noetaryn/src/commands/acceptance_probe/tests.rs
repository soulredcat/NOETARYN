// SPDX-License-Identifier: Apache-2.0
//! The acceptance probe on fresh checkpoints: the gate takes neither a seed
//! nor a spec, judges only NOE's backbone and fails when a criterion fails,
//! and a backbone candidate is decoded and judged end to end.

use std::path::Path;

use clap::Parser;
use noetaryn_learn::backbone::{AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Hybrid, Objective, Recursion};
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::backbone::{save_backbone_checkpoint, BackboneTrainConfig, Schedule};
use noetaryn_learn::training::{checkpoint_bytes, TrainConfig, TrainState};
use noetaryn_store::ObjectStore;
use noetaryn_tokenizer::bpe::{fit, ChunkCounts, FIRST_MERGE};

use super::*;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    probe: ProbeArgs,
}

fn parse(args: &[&str]) -> Result<ProbeArgs, clap::Error> {
    Cli::try_parse_from(std::iter::once("acceptance-probe").chain(args.iter().copied())).map(|c| c.probe)
}

/// A byte-level tokenizer v2 with no merges, stored in a fresh object store.
fn tokenizer(dir: &Path) -> Bpe {
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let store = LocalCas::init(dir.join("cas"), Default::default()).unwrap();
    store.put_bytes(&bpe.spec_bytes()).unwrap();
    store.put_bytes(&bpe.merges_bytes()).unwrap();
    bpe
}

/// An untrained backbone whose context holds a three-question session of
/// byte tokens.
fn backbone(path: &Path, bpe: &Bpe) -> (BackboneLayout, TrainState) {
    let cfg = BackboneTrainConfig {
        backbone: BackboneConfig {
            vocab: bpe.vocab_size() as usize, ctx: 4096, d_model: 16,
            prelude: "G".parse().unwrap(), core: "AG".parse().unwrap(), coda: "".parse().unwrap(),
            attention: AttentionShape { heads: 2, kv_heads: 1, head_dim: 8, window: 64, rope_base: 10_000.0 },
            delta: DeltaShape { heads: 2, key_dim: 4, value_dim: 8, conv: 3 },
            d_ff: 32, recursion: Recursion { inner: 1, outer: 1, halt_threshold: 0.5 }, steps: Steps::Shared,
        },
        optimizer: Hybrid::default(), objective: Objective { entropy: 0.0, deep_supervision: 0.0 }, seed: 5, steps: 1,
        batch_sequences: 1, micro_batch: 1, lr: 1e-3, min_lr: 1e-4, warmup_steps: 0, schedule: Schedule::Cosine, log_every: 1, eval_every: 1,
        checkpoint_every: 1, tokenizer: Some(bpe.digest()), corpus: None, mixture: None,
    };
    let layout = BackboneLayout::new(cfg.backbone.clone());
    let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
    save_backbone_checkpoint(path, &cfg, &layout, &state).unwrap();
    (layout, state)
}

#[test]
fn the_gate_fixes_its_exam_and_judges_only_the_backbone() {
    let common = ["--checkpoint", "c", "--cas", "s"];
    assert!(parse(&common).is_err(), "a measurement needs its seed and spec");
    assert!(parse(&[&common[..], &["--gate", "--seed", "1"]].concat()).is_err(), "the gate chooses its own seed");
    assert!(parse(&[&common[..], &["--gate", "--spec", "x"]].concat()).is_err(), "the gate's exam is fixed");
    assert!(parse(&[&common[..], &["--gate"]].concat()).unwrap().gate);

    let dir = tempfile::tempdir().unwrap();
    let bpe = tokenizer(dir.path());
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 64, d_model: 16, n_layer: 1, n_head: 1, d_ff: 32, steps: Steps::Shared };
    let cfg = TrainConfig { model, seed: 3, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001, warmup_steps: 0,
        weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0, log_every: 1, eval_every: 1, checkpoint_every: 1,
        tokenizer: Some(bpe.digest()), micro_batch: None, validation_sequences: None, corpus: None, dialogue_base: None,
        dialogue_packing: None, replay_per_million: None };
    let layout = Layout::new(model);
    let transformer = dir.path().join("transformer");
    std::fs::write(&transformer, checkpoint_bytes(&cfg, &layout, &TrainState::fresh(&layout, 3)).unwrap()).unwrap();
    let (checkpoint, cas) = (transformer.to_str().unwrap(), dir.path().join("cas"));
    let refused = run(&parse(&["--checkpoint", checkpoint, "--cas", cas.to_str().unwrap(), "--gate"]).unwrap()).unwrap_err();
    assert!(refused.to_string().contains("NOE's backbone"), "{refused}");

    assert!(verdict(true, &["grounded", "taught"]).unwrap_err().to_string().ends_with("grounded, taught"));
    assert!(verdict(true, &[]).is_ok() && verdict(false, &["grounded"]).is_ok(), "only the gate decides");
}

#[test]
fn a_backbone_candidate_is_decoded_and_judged() {
    let dir = tempfile::tempdir().unwrap();
    let bpe = tokenizer(dir.path());
    let path = dir.path().join("backbone");
    let (layout, state) = backbone(&path, &bpe);
    if let Err(e) = BackboneInference::new(0, &layout, &state.params, BACKBONE_DEVICE_SEQUENCES) {
        eprintln!("SKIPPED: {e}");
        return;
    }
    let spec = AcceptanceSpec { sessions: 800, questions: 3, known: 4, absent: 4, max_answer_tokens: 2 };
    let (spec_path, replies, cas) = (dir.path().join("spec.json"), dir.path().join("replies.jsonl"), dir.path().join("cas"));
    std::fs::write(&spec_path, serde_json::to_vec(&spec).unwrap()).unwrap();
    let args = [
        "--checkpoint", path.to_str().unwrap(), "--cas", cas.to_str().unwrap(), "--spec",
        spec_path.to_str().unwrap(), "--seed", "9", "--replies", replies.to_str().unwrap(),
    ];
    run(&parse(&args).unwrap()).unwrap();
    let turns: Vec<serde_json::Value> = std::fs::read_to_string(&replies).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(turns.len(), spec.sessions * spec.questions, "every question is decoded and judged");
    assert!(turns.iter().all(|t| t["right"].is_boolean() && t["frame"].is_string()));
}
