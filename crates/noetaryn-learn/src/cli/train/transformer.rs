// SPDX-License-Identifier: Apache-2.0
//! `train`: one training run of the Transformer family with checkpoints and
//! evaluation.

use std::fs;
use std::io::{self};
use std::path::PathBuf;

use clap::Args;
use noetaryn_learn::compute::cuda::blas;
use noetaryn_learn::compute::cuda::mixed::MixedStepper;
use noetaryn_learn::corpus::dataset::emit;
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::training::{self, ensure_checkpoint_room, load_checkpoint, load_frozen_checkpoint, peak_rss_bytes, CorpusInput, DialoguePacking, FrozenCheckpoint, Stepper, TrainConfig, TrainState};
use noetaryn_learn::build_features;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::super::*;
use super::data::{corpus, corpus_input, invalid, synthetic, Data};

#[derive(Args, Debug)]
pub(in crate::cli) struct TrainArgs {
    /// Synthetic dataset directory (tokenizer v1).
    #[arg(long, conflicts_with = "tokens")]
    pub(super) data: Option<PathBuf>,
    /// Token manifest published by `noetaryn-data tokenize` (tokenizer v2),
    /// read from the CAS at `--cas`; current rights are checked using NOETARYN_PG.
    #[arg(long, requires = "cas")]
    pub(super) tokens: Option<Digest>,
    #[arg(long)]
    pub(super) cas: Option<PathBuf>,
    /// Branches of the token manifest's knowledge tree to read, as
    /// FACET=VALUE[,VALUE], such as form=article or kind=wikipedia,dolly;
    /// repeat for more facets. Default: the whole tree. A resumed run
    /// keeps its own.
    #[arg(long = "select", value_name = "FACET=VALUES", requires = "tokens")]
    pub(super) select: Vec<String>,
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
    /// Rows per million of each packed tuning batch drawn from the whole
    /// token manifest with every next token a target, so tuning replays
    /// general language.
    #[arg(long, requires = "pack_dialogue")]
    pub(super) replay_per_million: Option<u32>,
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

/// A new run, or one initialized from a trained base of the data's tokenizer.
/// The base may itself be tuned: `dialogue_base` names its digest, and the
/// base records its own, so the chain stays traceable.
fn fresh(a: &TrainArgs, data: &Data, base: Option<(Digest, FrozenCheckpoint)>, corpus: Option<CorpusInput>) -> io::Result<(TrainConfig, Layout, TrainState)> {
    let (model, dialogue_base) = if let Some((digest, loaded)) = &base {
        if loaded.step == 0 || loaded.config.tokenizer != data.tokenizer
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
        corpus,
        dialogue_base,
        dialogue_packing: a.pack_dialogue.then_some(DialoguePacking::BestFitV1),
        replay_per_million: a.replay_per_million,
    };
    cfg.validate().map_err(|e| invalid(&e))?;
    let layout = Layout::new(cfg.model);
    let state = match base {
        Some((_, loaded)) => TrainState::initialized(loaded.params, cfg.seed),
        None => TrainState::fresh(&layout, cfg.seed),
    };
    Ok((cfg, layout, state))
}

pub(in crate::cli) fn run_train(a: TrainArgs) -> io::Result<()> {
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
    // A resumed run keeps its corpus. A run initialized from a base may
    // continue on another token manifest of the same tokenizer (checked
    // below); its validation split is then that manifest's own.
    let pinned = resumed.as_ref().and_then(|l| l.config.corpus.as_ref());
    let input = corpus_input(pinned, a.tokens, &a.select, a.valid_per_million)?;
    let replay = resumed.as_ref().map_or(a.replay_per_million, |l| l.config.replay_per_million).is_some();
    let data = match (&a.data, &input, &a.cas) {
        (Some(dir), None, _) => synthetic(dir, a.control, seed)?,
        (None, Some(_), _) if a.control => return Err(invalid("a token manifest has no control shard")),
        (None, Some(input), Some(cas)) => corpus(cas, input, seed, threads, assistant_only, replay)?,
        _ => return Err(invalid("give --data, or --tokens with --cas")),
    };
    let (cfg, layout, mut state) = match resumed {
        Some(loaded) => (loaded.config, loaded.layout, loaded.state),
        None => fresh(&a, &data, base, input)?,
    };
    if cfg.model.vocab != data.vocab || cfg.tokenizer != data.tokenizer {
        return Err(invalid("the checkpoint was trained with another tokenizer than the data's"));
    }
    ensure_checkpoint_room(&ckpt, layout.total)?;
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
    let summary = training::train(&cfg, &layout, &data.stream, &data.valid,
        data.replay.as_ref().map(|(stream, valid)| training::Replay { stream, valid }), &mut state, &mut backend, threads, stop_at, Some(&ckpt), |e| {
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
