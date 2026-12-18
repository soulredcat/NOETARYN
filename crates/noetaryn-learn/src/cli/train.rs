// SPDX-License-Identifier: Apache-2.0
//! `train`: one training run with checkpoints and evaluation.

use std::fs;
use std::io::{self};

use noetaryn_learn::corpus::dataset::{self, emit};
use noetaryn_learn::model::Layout;
use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::compute::cuda::mixed::MixedStepper;
use noetaryn_learn::training::{self, load_checkpoint, peak_rss_bytes, Stepper, TokenStream, TrainConfig, TrainState};
use noetaryn_learn::build_features;
use noetaryn_store::Digest;
use serde_json::json;

use super::*;

pub(super) fn run_train(a: TrainArgs) -> io::Result<()> {
    let threads = threads_or_default(a.threads);
    let record = dataset::open(&a.data, "dataset.json")?;
    let shard_name = if a.control { "control-train.ntks" } else { "train.ntks" };
    fs::create_dir_all(&a.out)?;
    let ckpt = a.out.join("checkpoint.safetensors");
    let (cfg, layout, mut state) = if a.resume {
        let loaded = load_checkpoint(&fs::read(&ckpt)?)?;
        (loaded.config, loaded.layout, loaded.state)
    } else {
        let cfg = TrainConfig {
            model: a.shape.model(),
            seed: a.seed,
            steps: a.steps,
            batch_sequences: a.batch,
            lr: a.lr,
            min_lr: a.min_lr,
            warmup_steps: a.warmup,
            weight_decay: a.weight_decay,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: a.grad_clip,
            log_every: a.log_every,
            eval_every: a.eval_every,
            checkpoint_every: a.checkpoint_every,
        };
        cfg.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let layout = Layout::new(cfg.model);
        let state = TrainState::fresh(&layout, cfg.seed);
        (cfg, layout, state)
    };
    let docs = dataset::read_shard_documents(&a.data.join(shard_name))?;
    let document_count = docs.len();
    let stream = TokenStream::pack(docs, cfg.seed);
    let valid = dataset::read_lines(&a.data.join("english-valid.txt"))?;
    let mut backend = MixedStepper::new(&cfg, &layout, &state, a.cuda_device)?;
    let run = json!({
        "format": "noetaryn.training-run",
        "format_version": 1,
        "train_config": cfg,
        "parameters": layout.total,
        "training_shard": shard_name,
        "training_shard_sha256": record.files.get(shard_name).map(|f| f.sha256.clone()),
        "dataset_generator": record.generator_version,
        "documents": document_count,
        "stream_tokens": stream.len(),
        "threads": threads,
        "backend": backend.backend(),
        "cublaslt_version": blas::version(),
        "gpu_engine_bytes": backend.engine().memory()?.engine_bytes,
        "build_features": build_features(),
        "resumed_from_step": state.step,
    });
    write_json(&a.out.join(format!("run-from-{}.json", state.step)), &run)?;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut stderr = io::stderr();
    let stop_at = a.stop_at.unwrap_or(u64::MAX);
    let summary = training::train(&cfg, &layout, &stream, &valid, &mut state, &mut backend, threads, stop_at, Some(&ckpt), |e| {
        emit(&mut log, e)?;
        emit(&mut stderr, e)
    })?;
    let mut out = serde_json::to_value(&summary).map_err(io::Error::other)?;
    out["peak_rss_bytes"] = json!(peak_rss_bytes());
    out["checkpoint_sha256"] = json!(Digest::of(&fs::read(&ckpt)?).to_hex());
    out["run"] = run;
    write_json(&a.out.join(format!("summary-{}.json", state.step)), &out)?;
    println!("{}", serde_json::to_string_pretty(&out).map_err(io::Error::other)?);
    Ok(())
}
