// SPDX-License-Identifier: Apache-2.0
//! `train`: one training run with checkpoints and evaluation, on a synthetic
//! dataset (tokenizer v1) or on a published token manifest (tokenizer v2).

use std::fs;
use std::io::{self};
use std::path::Path;

use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::compute::cuda::mixed::MixedStepper;
use noetaryn_learn::corpus::dataset::{self, emit};
use noetaryn_learn::corpus::{tokenizer, tokens};
use noetaryn_learn::evaluation::scoring::TokenDocs;
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::training::{self, load_checkpoint, peak_rss_bytes, Stepper, TokenStream, TrainConfig, TrainState};
use noetaryn_learn::build_features;
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

use super::*;

/// The data of a run and what its run record says about it.
struct Data {
    stream: TokenStream,
    valid: TokenDocs,
    documents: usize,
    vocab: usize,
    tokenizer: Option<Digest>,
    record: Value,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn synthetic(dir: &Path, control: bool, seed: u64) -> io::Result<Data> {
    let record = dataset::open(dir, "dataset.json")?;
    let shard_name = if control { "control-train.ntks" } else { "train.ntks" };
    let docs = dataset::read_shard_documents(&dir.join(shard_name))?;
    Ok(Data {
        documents: docs.len(),
        stream: TokenStream::pack(docs, seed),
        valid: TokenDocs::bytes_v1(&dataset::read_lines(&dir.join("english-valid.txt"))?),
        vocab: tokenizer::VOCAB_SIZE,
        tokenizer: None,
        record: json!({
            "training_shard": shard_name,
            "training_shard_sha256": record.files.get(shard_name).map(|f| f.sha256.clone()),
            "dataset_generator": record.generator_version,
        }),
    })
}

fn corpus(cas: &Path, manifest: &Digest, valid_per_million: u32, seed: u64, threads: usize) -> io::Result<Data> {
    let cas = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let c = tokens::load(&cas, manifest, valid_per_million, seed, threads)?;
    let identity = c.tokenizer.digest();
    Ok(Data {
        record: json!({
            "token_manifest": manifest.to_hex(),
            "tokenizer": identity.to_hex(),
            "valid_per_million": valid_per_million,
            "valid_documents": c.valid.docs.len(),
            "valid_bytes": c.valid.bytes,
        }),
        stream: c.train,
        valid: c.valid,
        documents: c.train_documents,
        vocab: c.tokenizer.vocab_size() as usize,
        tokenizer: Some(identity),
    })
}

fn fresh(a: &TrainArgs, data: &Data) -> io::Result<(TrainConfig, Layout, TrainState)> {
    let cfg = TrainConfig {
        model: ModelConfig { vocab: data.vocab, ..a.shape.model() },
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
        tokenizer: data.tokenizer,
        micro_batch: a.micro_batch,
    };
    cfg.validate().map_err(|e| invalid(&e))?;
    let layout = Layout::new(cfg.model);
    let state = TrainState::fresh(&layout, cfg.seed);
    Ok((cfg, layout, state))
}

pub(super) fn run_train(a: TrainArgs) -> io::Result<()> {
    let threads = threads_or_default(a.threads);
    fs::create_dir_all(&a.out)?;
    let ckpt = a.out.join("checkpoint.safetensors");
    let resumed = if a.resume { Some(load_checkpoint(&fs::read(&ckpt)?)?) } else { None };
    let seed = resumed.as_ref().map_or(a.seed, |l| l.config.seed);
    let data = match (&a.data, &a.tokens, &a.cas) {
        (Some(dir), None, _) => synthetic(dir, a.control, seed)?,
        (None, Some(_), _) if a.control => return Err(invalid("a token manifest has no control shard")),
        (None, Some(manifest), Some(cas)) => corpus(cas, manifest, a.valid_per_million, seed, threads)?,
        _ => return Err(invalid("give --data, or --tokens with --cas")),
    };
    let (cfg, layout, mut state) = match resumed {
        Some(loaded) => (loaded.config, loaded.layout, loaded.state),
        None => fresh(&a, &data)?,
    };
    if cfg.model.vocab != data.vocab || cfg.tokenizer != data.tokenizer {
        return Err(invalid("the checkpoint was trained with another tokenizer than the data's"));
    }
    let mut backend = MixedStepper::new(&cfg, &layout, &state, a.cuda_device)?;
    let mut run = json!({
        "format": "noetaryn.training-run",
        "format_version": 1,
        "train_config": cfg,
        "parameters": layout.total,
        "documents": data.documents,
        "stream_tokens": data.stream.len(),
        "threads": threads,
        "backend": backend.backend(),
        "cublaslt_version": blas::version(),
        "gpu_engine_bytes": backend.engine().memory()?.engine_bytes,
        "build_features": build_features(),
        "resumed_from_step": state.step,
    });
    if let (Some(fields), Value::Object(extra)) = (run.as_object_mut(), data.record) {
        fields.extend(extra);
    }
    write_json(&a.out.join(format!("run-from-{}.json", state.step)), &run)?;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut stderr = io::stderr();
    let stop_at = a.stop_at.unwrap_or(u64::MAX);
    let summary = training::train(&cfg, &layout, &data.stream, &data.valid, &mut state, &mut backend, threads, stop_at, Some(&ckpt), |e| {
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
