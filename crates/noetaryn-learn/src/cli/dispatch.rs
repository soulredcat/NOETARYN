// SPDX-License-Identifier: Apache-2.0
//! Runs one command.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::time::Instant;

use noetaryn_learn::backbone::{gradient_check, step_invariance, BackboneConfig, BackboneLayout, Hybrid, Objective};
use noetaryn_learn::compute::cuda::{backbone as cuda_backbone, muon};
use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::model::Steps;
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::corpus::dataset::{self, Exam};
use noetaryn_learn::corpus::gate_data::{self, GateSeeds};
use noetaryn_learn::corpus::grounded_data::{self, GroundedSeed};
use noetaryn_learn::evaluation::candidate::{Candidate, BACKBONE_DEVICE_SEQUENCES};
use noetaryn_learn::evaluation::scoring::{evaluate, majority};
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::model::ngram::NGram;
use noetaryn_learn::evaluation::stats::Spread;
use noetaryn_learn::corpus::synth::{Corpus, SplitSeeds};
use noetaryn_learn::training::backbone::BackboneTrainConfig;
use noetaryn_learn::training::{load_frozen_checkpoint, CorpusInput};
use noetaryn_store::formats::tree::Selection;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::*;

pub(crate) fn run(cli: Cli) -> io::Result<()> {
    match cli.cmd {
        Cmd::GateData { seeds, config, out } => {
            let seeds: GateSeeds = read_json(&seeds)?;
            let record = gate_data::write_working_state(&read_json(&config)?, seeds.train, seeds.control, &out)?;
            println!("{}", serde_json::to_string_pretty(&record.files).map_err(io::Error::other)?);
        }
        Cmd::GroundedData { seed, config, out } => {
            let seed: GroundedSeed = read_json(&seed)?;
            let record = grounded_data::write_grounded(&read_json(&config)?, seed.train, &out)?;
            println!("{}", serde_json::to_string_pretty(&record.files).map_err(io::Error::other)?);
        }
        Cmd::Generate { seeds, config, train_out, exam_out } => {
            let seeds: SeedFile = read_json(&seeds)?;
            let config = match config {
                Some(p) => read_json(&p)?,
                None => DEFAULT_SYNTH,
            };
            config.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let started = Instant::now();
            let corpus = Corpus::generate(&config, &SplitSeeds { train: seeds.train, valid: seeds.valid, test: seeds.test });
            if corpus.audit.collisions != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "split collision detected"));
            }
            let (train, exam) = dataset::write(&corpus, &config, seeds.control, &train_out, &exam_out)?;
            let out = json!({
                "train": train,
                "exam_files": exam.files,
                "train_record_sha256": Digest::of(&fs::read(train_out.join("dataset.json"))?).to_hex(),
                "exam_record_sha256": Digest::of(&fs::read(exam_out.join("exam.json"))?).to_hex(),
                "seconds": started.elapsed().as_secs_f64(),
            });
            println!("{}", serde_json::to_string_pretty(&out).map_err(io::Error::other)?);
        }
        Cmd::Train(a) => run_train(a)?,
        Cmd::InspectCheckpoint { checkpoint } => {
            let bytes = fs::read(checkpoint)?;
            let ck = load_frozen_checkpoint(&bytes)?;
            let report = json!({"sha256": Digest::of(&bytes).to_hex(), "step": ck.step,
                "parameters": ck.layout.total, "tokenizer": ck.config.tokenizer, "corpus": ck.config.corpus});
            println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
        }
        Cmd::InspectDialogue { tokens, cas, select, ctx, valid_per_million, threads } => {
            let selection = Selection::parse(&select).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            let report = inspect_dialogue::run(tokens, &selection, &cas, ctx, valid_per_million, threads_or_default(threads))?;
            println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
        }
        Cmd::ValidateCorpus { checkpoint, cas, tokens, select, valid_per_million, assistant_only, threads, device } => {
            let selection = Selection::parse(&select).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            let other = tokens.map(|token_manifest| CorpusInput { token_manifest, selection, valid_per_million });
            let report = validate_corpus::run(&checkpoint, &cas, other, assistant_only, threads_or_default(threads), device)?;
            println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
        }
        Cmd::ProbeChains { checkpoint, answer, items, seed, device, out } => {
            super::probe::run(&checkpoint, answer, items.get(), seed, device, &out)?;
        }
        Cmd::GpuCheck { seed, batch, steps, bench_batches, bench_steps, device, shape, vocab, masked_targets, packed_targets, validation_sequences, out } => {
            let model = ModelConfig { vocab, ..shape.model() };
            let mode = gpu_check::CheckMode { masked: masked_targets, packed: packed_targets, validation_sequences };
            let report = gpu_check::run(model, seed, (batch, steps), &bench_batches, bench_steps, device, mode)?;
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
        }
        Cmd::Evaluate { exam, checkpoint, init_seed, shape, out, threads, device } => {
            let threads = threads_or_default(threads);
            let started = Instant::now();
            let loaded = Exam::load(&exam)?;
            // In FP32 on the device, agreeing with the CPU scorer to FP32 rounding.
            let score = |layout: &Layout, params: &[f32]| evaluate(&mut InferEngine::new(layout, params, device, EVALUATION_SHARE)?, &splits(&loaded), threads);
            let (candidate, metrics) = if let Some(path) = checkpoint {
                let bytes = fs::read(&path)?;
                let loaded_candidate = Candidate::load(&bytes)?;
                let checkpoint_sha256 = Digest::of(&bytes).to_hex();
                drop(bytes);
                loaded_candidate.require_tokenizer_v1()?;
                match &loaded_candidate {
                    Candidate::Transformer(ck) => {
                        let metrics = score(&ck.layout, &ck.params)?;
                        let candidate = json!({
                            "kind": "transformer",
                            "scoring": "cuda",
                            "checkpoint_sha256": checkpoint_sha256,
                            "step": ck.step,
                            "parameters": ck.layout.total,
                            "train_config": ck.config,
                        });
                        (candidate, metrics)
                    }
                    // Under the exit rule, with the evaluator's fixed batch.
                    Candidate::Backbone(b) => {
                        let mut device = BackboneInference::new(device, &b.layout, &b.state.params, BACKBONE_DEVICE_SEQUENCES)?;
                        let metrics = evaluate(&mut device, &splits(&loaded), threads)?;
                        let mut candidate = loaded_candidate.record();
                        candidate["kind"] = json!("backbone");
                        candidate["scoring"] = json!("cuda");
                        candidate["checkpoint_sha256"] = json!(checkpoint_sha256);
                        candidate["train_config"] = json!(b.config);
                        (candidate, metrics)
                    }
                }
            } else {
                let seed = init_seed.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "give --checkpoint or --init-seed"))?;
                let model = shape.model();
                model.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                let layout = Layout::new(model);
                let params = layout.init(seed);
                let metrics = score(&layout, &params)?;
                (json!({"kind": "random_init", "scoring": "cuda", "init_seed": seed, "parameters": layout.total, "model": model}), metrics)
            };
            let report = exam_report(&exam, candidate, metrics, threads, started, loaded)?;
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report.metrics).map_err(io::Error::other)?);
        }
        Cmd::Baselines { data, exam, orders, out, threads } => {
            let threads = threads_or_default(threads);
            dataset::open(&data, "dataset.json")?;
            let loaded = Exam::load(&exam)?;
            let docs = dataset::read_shard_documents(&data.join("train.ntks"))?;
            let train_examples = dataset::read_jsonl(&data.join("reasoning-train.jsonl"))?;
            let mut reports = Vec::new();
            for order in orders {
                let started = Instant::now();
                let mut model = NGram::new(order);
                for d in &docs {
                    model.observe(d);
                }
                let metrics = evaluate(&mut model, &splits(&loaded), threads)?;
                let candidate = json!({"kind": "ngram_witten_bell", "order": order, "contexts": model.contexts()});
                reports.push(exam_report(&exam, candidate, metrics, threads, started, loaded.clone())?);
            }
            let maj = json!({
                "kind": "majority_answer",
                "reasoning_iid": majority(&train_examples, &loaded.reasoning_test),
                "reasoning_ood": majority(&train_examples, &loaded.reasoning_ood),
            });
            let all = json!({"format": "noetaryn.g1-baselines", "format_version": 1, "ngram": reports, "majority": maj});
            write_json(&out, &all)?;
            println!("{}", serde_json::to_string_pretty(&all["majority"]).map_err(io::Error::other)?);
        }
        Cmd::Verdict { runs, protocol, out } => run_verdict(&runs, &protocol, &out)?,
        Cmd::BackboneCheck(a) => backbone_check(a)?,
        Cmd::BackboneConditioning(a) => conditioning::run(a)?,
        Cmd::BackboneTrain(a) => run_backbone_train(a)?,
        Cmd::BackboneProfile(a) => backbone_profile(a)?,
        Cmd::Summarize { evals, out } => {
            let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            let mut candidates = Vec::new();
            for path in &evals {
                let report: Value = read_json(path)?;
                candidates.push(json!({"file": path.file_name().and_then(|n| n.to_str()), "candidate": report["candidate"]}));
                let m = &report["metrics"];
                series.entry("english_test.bits_per_byte".into()).or_default().push(m["english_test"]["bits_per_byte"].as_f64().unwrap_or(f64::NAN));
                for group in ["agreement", "reasoning_iid", "reasoning_ood"] {
                    if let Some(obj) = m[group].as_object() {
                        for (k, v) in obj {
                            series.entry(format!("{group}.{k}")).or_default().push(v["rate"].as_f64().unwrap_or(f64::NAN));
                        }
                    }
                }
            }
            let spreads: BTreeMap<String, Spread> = series.iter().map(|(k, v)| (k.clone(), Spread::of(v))).collect();
            let summary = json!({"format": "noetaryn.g1-summary", "format_version": 1, "runs": candidates, "metrics": spreads});
            write_json(&out, &summary)?;
            let mut stdout = io::stdout();
            for (k, s) in &spreads {
                writeln!(stdout, "{k:44} mean {:.4} std {:.4} [{:.4}, {:.4}] n={}", s.mean, s.std, s.min, s.max, s.runs)?;
            }
        }
    }
    Ok(())
}

/// The backbone's qualification on a declared shape: the reference's
/// gradient and step invariance, and with a device the agreement of the
/// GPU paths with the reference.
fn backbone_profile(a: BackboneProfileArgs) -> io::Result<()> {
    let cfg: BackboneTrainConfig = read_json(&a.config)?;
    cfg.validate().map_err(invalid)?;
    let layout = BackboneLayout::new(cfg.backbone.clone());
    let p = cuda_backbone::profile(&layout, cfg.optimizer, cfg.objective, a.cuda_device, cfg.batch_sequences, cfg.micro_batch, a.steps, cfg.seed)?;
    write_json(&a.out, &json!({"config": cfg, "parameters": layout.parameters(), "profile": p}))?;
    println!("{:.0} tokens/s, update {:.1}% and engine GPU time {:.1}% of a step", p.tokens_per_second, 100.0 * p.update_seconds / p.step_seconds, 100.0 * p.engine_seconds / p.step_seconds);
    for k in p.kernels.iter().take(12) {
        let resources = k.registers.zip(k.local_bytes).map_or_else(String::new, |(r, l)| format!(" ({r} registers, {l} local bytes)"));
        println!("{:6.1}% {:>7} {}{resources}", 100.0 * k.share, k.launches, k.name);
    }
    Ok(())
}

fn backbone_check(a: BackboneCheckArgs) -> io::Result<()> {
    let config: BackboneConfig = read_json(&a.config)?;
    config.validate().map_err(invalid)?;
    let layout = BackboneLayout::new(config.clone());
    let mut params = layout.init(a.seed);
    let mut rng = Rng::stream(a.seed, "backbone-check");
    layout.perturb(&mut params, &mut rng, a.noise);
    let window: Vec<u32> = (0..=config.ctx).map(|_| rng.below(config.vocab as u64) as u32).collect();
    let weights = Objective { entropy: a.entropy, deep_supervision: a.deep_supervision };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let gradient = gradient_check(&layout, &params, &window, weights, a.probes, a.step, a.seed, threads);
    let invariance = (config.steps == Steps::Isolated && config.vocab >= 257).then(|| step_invariance(&layout, &params)).transpose().map_err(invalid)?;
    let engine = a.device.map(|device| cuda_backbone::parity(&layout, &params, weights, device, 2, a.seed)).transpose()?;
    let inference = a.device.map(|device| cuda_backbone::infer_parity(&layout, &params, device, 4, a.seed)).transpose()?;
    let optimizer = a.device.map(|device| muon::parity(&layout, &params, Hybrid::default(), device, 3, a.seed)).transpose()?;
    write_json(&a.out, &json!({"config": config, "parameters": layout.parameters(), "noise": a.noise, "step": a.step, "gradient": gradient, "step_invariance": invariance, "engine": engine, "inference": inference, "optimizer": optimizer}))?;
    let (engine_passed, optimizer_passed) = (engine.as_ref().is_none_or(|e| e.passed), optimizer.as_ref().is_none_or(|o| o.passed));
    // At noise 0 the halting head sits at the threshold, so no exit is
    // decisive; every check with noise must compare rows.
    let inference_passed = inference.as_ref().is_none_or(|i| i.passed && (i.compared > 0 || a.noise == 0.0));
    if !gradient.passed || invariance == Some(false) || !engine_passed || !inference_passed || !optimizer_passed {
        return Err(invalid(format!("backbone check failed: tolerance ratio {:.3}, step invariance {invariance:?}, engine parity {engine_passed}, inference parity {inference_passed}, optimizer parity {optimizer_passed}", gradient.max_ratio)));
    }
    Ok(())
}
