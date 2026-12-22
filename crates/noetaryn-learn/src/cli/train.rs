// SPDX-License-Identifier: Apache-2.0
//! `train`: one training run with checkpoints and evaluation, on a synthetic
//! dataset (tokenizer v1) or on a published token manifest (tokenizer v2).

use std::fs;
use std::io::{self};
use std::path::{Path, PathBuf};

use clap::Args;
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::compute::cuda::mixed::MixedStepper;
use noetaryn_learn::corpus::dataset::{self, emit};
use noetaryn_learn::corpus::{tokenizer, tokens};
use noetaryn_learn::evaluation::scoring::TokenDocs;
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::training::{self, load_checkpoint, load_frozen_checkpoint, peak_rss_bytes, CorpusInput, DialoguePacking, FrozenCheckpoint, Stepper, TokenStream, TrainConfig, TrainState};
use noetaryn_learn::build_features;
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

use super::*;

#[derive(Args, Debug)]
pub(super) struct TrainArgs {
    /// Synthetic dataset directory (tokenizer v1).
    #[arg(long, conflicts_with = "tokens")]
    pub(super) data: Option<PathBuf>,
    /// Token manifest published by `noetaryn-data tokenize` (tokenizer v2),
    /// read from the CAS at `--cas`; current rights are checked using NOETARYN_PG.
    #[arg(long, requires = "cas")]
    pub(super) tokens: Option<Digest>,
    #[arg(long)]
    pub(super) cas: Option<PathBuf>,
    /// Documents of the token manifest held out for validation, per million.
    #[arg(long, default_value_t = 1000)]
    pub(super) valid_per_million: u32,
    #[arg(long)]
    pub(super) out: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub(super) seed: u64,
    /// Train on the label-shuffled control shard instead of the real one.
    #[arg(long)]
    pub(super) control: bool,
    /// Fine-tune on assistant answers only, using the dialogue shards of --tokens.
    #[arg(long, requires = "tokens")]
    pub(super) assistant_only: bool,
    /// Pack independent assistant windows into shared physical rows.
    #[arg(long, requires = "assistant_only", conflicts_with = "resume")]
    pub(super) pack_dialogue: bool,
    /// Start a new optimizer from a trained local base checkpoint.
    #[arg(long, requires = "assistant_only", conflicts_with = "resume")]
    pub(super) init_from: Option<PathBuf>,
    /// Continue from `<out>/checkpoint.safetensors`.
    #[arg(long)]
    pub(super) resume: bool,
    /// CPU threads for validation scoring.
    #[arg(long)]
    pub(super) threads: Option<usize>,
    /// Stop early at this step (the schedule still spans --steps).
    #[arg(long)]
    pub(super) stop_at: Option<u64>,
    #[arg(long, default_value_t = 4000)]
    pub(super) steps: u64,
    #[arg(long, default_value_t = 32)]
    pub(super) batch: usize,
    /// Sequences per micro-batch, recorded in the run (default: planned
    /// from the device's total memory).
    #[arg(long)]
    pub(super) micro_batch: Option<usize>,
    /// Pin the simultaneous validation sequences (default: fixed device plan).
    #[arg(long)]
    pub(super) validation_sequences: Option<usize>,
    #[arg(long, default_value_t = 1e-3)]
    pub(super) lr: f32,
    #[arg(long, default_value_t = 1e-4)]
    pub(super) min_lr: f32,
    #[arg(long, default_value_t = 200)]
    pub(super) warmup: u64,
    #[arg(long, default_value_t = 0.1)]
    pub(super) weight_decay: f32,
    #[arg(long, default_value_t = 1.0)]
    pub(super) grad_clip: f32,
    #[command(flatten)]
    pub(super) shape: ShapeArgs,
    #[arg(long, default_value_t = 50)]
    pub(super) log_every: u64,
    #[arg(long, default_value_t = 500)]
    pub(super) eval_every: u64,
    #[arg(long, default_value_t = 500)]
    pub(super) checkpoint_every: u64,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub(super) cuda_device: usize,
}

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

/// Validate the live catalog before reading training shards. Tokenized
/// bytes are immutable, but a source's current rights may be withdrawn.
pub(super) fn require_corpus_admission(manifest: &Digest) -> io::Result<()> {
    let spec = ConnectionSpec::from_env().map_err(io::Error::other)?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let admitted = runtime.block_on(async {
        Catalog::open(&spec).await?.manifest_admitted(manifest).await
    }).map_err(io::Error::other)?;
    if !admitted {
        return Err(invalid("token manifest or its data lineage is not currently admitted in the catalog"));
    }
    Ok(())
}

fn corpus(cas: &Path, manifest: &Digest, valid_per_million: u32, seed: u64, threads: usize, assistant_only: bool) -> io::Result<Data> {
    require_corpus_admission(manifest)?;
    let cas = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let c = if assistant_only {
        tokens::load_dialogue(&cas, manifest, valid_per_million, seed, threads)?
    } else {
        tokens::load(&cas, manifest, valid_per_million, seed, threads)?
    };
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

fn fresh(a: &TrainArgs, data: &Data, base: Option<(Digest, FrozenCheckpoint)>, valid_per_million: u32) -> io::Result<(TrainConfig, Layout, TrainState)> {
    let (model, dialogue_base) = if let Some((digest, loaded)) = &base {
        if loaded.step == 0 || loaded.config.dialogue_base.is_some() || loaded.config.tokenizer != data.tokenizer
            || loaded.config.model.vocab != data.vocab
        {
            return Err(invalid("dialogue tuning needs a trained base checkpoint using the same tokenizer"));
        }
        (loaded.config.model, Some(*digest))
    } else {
        (ModelConfig { vocab: data.vocab, ..a.shape.model() }, None)
    };
    let cfg = TrainConfig {
        model,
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
        validation_sequences: a.validation_sequences,
        corpus: a.tokens.map(|token_manifest| CorpusInput { token_manifest, valid_per_million }),
        dialogue_base,
        dialogue_packing: a.pack_dialogue.then_some(DialoguePacking::BestFitV1),
    };
    cfg.validate().map_err(|e| invalid(&e))?;
    let layout = Layout::new(cfg.model);
    let state = match base {
        Some((_, loaded)) => TrainState::initialized(loaded.params, cfg.seed),
        None => TrainState::fresh(&layout, cfg.seed),
    };
    Ok((cfg, layout, state))
}

pub(super) fn run_train(a: TrainArgs) -> io::Result<()> {
    let threads = threads_or_default(a.threads);
    fs::create_dir_all(&a.out)?;
    let ckpt = a.out.join("checkpoint.safetensors");
    let resumed = if a.resume { Some(load_checkpoint(&fs::read(&ckpt)?)?) } else { None };
    let tuning = resumed.as_ref().is_some_and(|l| l.config.dialogue_base.is_some());
    if a.assistant_only && resumed.is_some() && !tuning {
        return Err(invalid("use a new dialogue run initialized from the base checkpoint"));
    }
    if a.assistant_only && !a.resume && a.init_from.is_none() {
        return Err(invalid("a new dialogue run requires --init-from"));
    }
    if a.assistant_only && !a.resume && ckpt.exists() {
        return Err(invalid("dialogue tuning needs a new output directory"));
    }
    let assistant_only = a.assistant_only || tuning;
    let seed = resumed.as_ref().map_or(a.seed, |l| l.config.seed);
    let base = a.init_from.as_ref().map(|path| -> io::Result<_> {
        let bytes = fs::read(path)?;
        Ok((Digest::of(&bytes), load_frozen_checkpoint(&bytes)?))
    }).transpose()?;
    let pinned = resumed.as_ref().and_then(|l| l.config.corpus).or_else(|| base.as_ref().and_then(|(_, l)| l.config.corpus));
    if a.init_from.is_some() && pinned.is_none() {
        return Err(invalid("base checkpoint must record its token manifest and validation split"));
    }
    if pinned.is_some_and(|c| a.tokens != Some(c.token_manifest)) {
        return Err(invalid("use the checkpoint's original token manifest"));
    }
    let valid_per_million = pinned.map_or(a.valid_per_million, |c| c.valid_per_million);
    let data = match (&a.data, &a.tokens, &a.cas) {
        (Some(dir), None, _) => synthetic(dir, a.control, seed)?,
        (None, Some(_), _) if a.control => return Err(invalid("a token manifest has no control shard")),
        (None, Some(manifest), Some(cas)) => corpus(cas, manifest, valid_per_million, seed, threads, assistant_only)?,
        _ => return Err(invalid("give --data, or --tokens with --cas")),
    };
    let (cfg, layout, mut state) = match resumed {
        Some(loaded) => (loaded.config, loaded.layout, loaded.state),
        None => fresh(&a, &data, base, valid_per_million)?,
    };
    if cfg.model.vocab != data.vocab || cfg.tokenizer != data.tokenizer {
        return Err(invalid("the checkpoint was trained with another tokenizer than the data's"));
    }
    let mut backend = MixedStepper::new(&cfg, &layout, &state, a.cuda_device)?;
    backend.prepare_validation()?;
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
        "gpu_free_bytes_after_validation_alloc": backend.engine().memory()?.device_free_bytes,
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
