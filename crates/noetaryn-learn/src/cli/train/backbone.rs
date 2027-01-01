// SPDX-License-Identifier: Apache-2.0
//! `backbone-train`: one training run of the hybrid backbone on the CUDA
//! engine from a run configuration file, with validation and resumable
//! checkpoints. The data arguments pin the run's data in its configuration.

use std::fs;
use std::io;
use std::path::PathBuf;

use clap::Args;
use noetaryn_learn::backbone::BackboneLayout;
use noetaryn_learn::build_features;
use noetaryn_learn::compute::cuda::backbone::BackboneStepper;
use noetaryn_learn::corpus::dataset::emit;
use noetaryn_learn::training::backbone::{load_backbone_checkpoint, train_backbone, BackboneTrainConfig};
use noetaryn_learn::training::{ensure_checkpoint_room, peak_rss_bytes, TrainState};
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::super::*;
use super::data::{corpus, corpus_input, invalid, synthetic};

#[derive(Args, Debug)]
pub(in crate::cli) struct BackboneTrainArgs {
    /// Configuration of a new run: JSON of the backbone, optimizer,
    /// objective and schedule.
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    pub(super) config: Option<PathBuf>,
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
    /// Train on the label-shuffled control shard of `--data` instead of the
    /// real one.
    #[arg(long, requires = "data")]
    pub(super) control: bool,
    /// Documents of the token manifest held out for validation, per million.
    #[arg(long, default_value_t = 1000)]
    pub(super) valid_per_million: u32,
    #[arg(long)]
    pub(super) out: PathBuf,
    /// Continue from `<out>/checkpoint.safetensors`.
    #[arg(long)]
    pub(super) resume: bool,
    /// Stop early at this step (the schedule still spans the configured steps).
    #[arg(long)]
    pub(super) stop_at: Option<u64>,
    /// CPU threads for loading a token manifest.
    #[arg(long)]
    pub(super) threads: Option<usize>,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub(super) cuda_device: usize,
}

pub(in crate::cli) fn run_backbone_train(a: BackboneTrainArgs) -> io::Result<()> {
    fs::create_dir_all(&a.out)?;
    let ckpt = a.out.join("checkpoint.safetensors");
    let resumed = a.resume.then(|| -> io::Result<_> { load_backbone_checkpoint(&fs::read(&ckpt)?) }).transpose()?;
    let mut cfg = match (&resumed, &a.config) {
        (Some(loaded), _) => loaded.config.clone(),
        (None, Some(path)) if !ckpt.exists() => serde_json::from_slice::<BackboneTrainConfig>(&fs::read(path)?).map_err(|e| invalid(&e.to_string()))?,
        (None, Some(_)) => return Err(invalid("the output directory holds a run: continue it with --resume")),
        (None, None) => return Err(invalid("give --config or --resume")),
    };
    if resumed.is_none() && (cfg.tokenizer.is_some() || cfg.corpus.is_some()) {
        return Err(invalid("a new run's configuration names no data: the data arguments pin it"));
    }
    let pinned = resumed.as_ref().and(cfg.corpus.as_ref());
    if resumed.is_some() && pinned.is_none() && a.tokens.is_some() {
        return Err(invalid("use the run's own synthetic data"));
    }
    let input = corpus_input(pinned, a.tokens, &a.select, a.valid_per_million)?;
    let data = match (&a.data, &input, &a.cas) {
        (Some(dir), None, _) => synthetic(dir, a.control, cfg.seed)?,
        (None, Some(input), Some(cas)) => corpus(cas, input, cfg.seed, threads_or_default(a.threads), false, false)?,
        _ => return Err(invalid("give --data, or --tokens with --cas")),
    };
    if resumed.is_none() {
        cfg.tokenizer = data.tokenizer;
        cfg.corpus = input;
    }
    if cfg.backbone.vocab != data.vocab || cfg.tokenizer != data.tokenizer {
        return Err(invalid("the run's vocabulary or tokenizer differs from the data's"));
    }
    cfg.validate().map_err(|e| invalid(&e))?;
    let (layout, mut state) = match resumed {
        Some(loaded) => (loaded.layout, loaded.state),
        None => {
            let layout = BackboneLayout::new(cfg.backbone.clone());
            let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
            (layout, state)
        }
    };
    ensure_checkpoint_room(&ckpt, layout.parameters())?;
    let mut stepper = BackboneStepper::new(a.cuda_device, &layout, cfg.optimizer, cfg.objective, cfg.micro_batch, &state)?;
    let mut run = json!({
        "format": "noetaryn.backbone-training-run",
        "format_version": 1,
        "train_config": cfg,
        "parameters": layout.parameters(),
        "documents": data.documents,
        "stream_tokens": data.stream.len(),
        "backend": format!("cuda:{} FP32 prototype engine", a.cuda_device),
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
    let summary = train_backbone(&cfg, &layout, &data.stream, &data.valid, &mut state, &mut stepper, stop_at, Some(&ckpt), |e| {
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
