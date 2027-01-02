// SPDX-License-Identifier: Apache-2.0
//! `backbone-train`: one training run of the hybrid backbone on the CUDA
//! engine from a run configuration file, with validation and resumable
//! checkpoints. The data arguments pin the run's data in its configuration;
//! a configuration with a `mixture` trains on the branches of its token
//! manifest under that mixture's rule. `--branch-from` starts a decay of
//! its own length from a stable checkpoint of a warmup-stable-decay run, on
//! the parent's data or on its own selection (`--select`) and mixture
//! (`--mixture`).

use std::fs;
use std::io;
use std::path::PathBuf;

use clap::Args;
use noetaryn_learn::backbone::BackboneLayout;
use noetaryn_learn::build_features;
use noetaryn_learn::compute::cuda::backbone::BackboneStepper;
use noetaryn_learn::corpus::dataset::emit;
use noetaryn_learn::training::backbone::{branch_onto, decay_state, load_backbone_checkpoint, train_backbone, train_backbone_mixed, BackboneTrainConfig, DecayData};
use noetaryn_learn::training::mixture::{MixtureConfig, MixtureState};
use noetaryn_learn::training::{ensure_checkpoint_room, peak_rss_bytes, Event, TrainState};
use noetaryn_store::formats::tree::Selection;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::super::*;
use super::data::{corpus, corpus_input, invalid, mixed_corpus, synthetic, Data, MixedData};

/// The data of a run: one stream, or the branches of its mixture.
enum Input {
    Stream(Data),
    Mixed(MixedData),
}

#[derive(Args, Debug)]
pub(in crate::cli) struct BackboneTrainArgs {
    /// Configuration of a new run: JSON of the backbone, optimizer,
    /// objective and schedule.
    #[arg(long, required_unless_present_any = ["resume", "branch_from"], conflicts_with_all = ["resume", "branch_from"])]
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
    /// keeps its own; a branched decay keeps its parent's unless it names
    /// its own.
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
    #[arg(long, conflicts_with = "branch_from")]
    pub(super) resume: bool,
    /// A stable checkpoint of a warmup-stable-decay run: train a decay of
    /// `--decay-steps` steps from it into the new directory `--out`, with
    /// the parent's configuration and data.
    #[arg(long, requires = "decay_steps")]
    pub(super) branch_from: Option<PathBuf>,
    /// Length of the branched decay.
    #[arg(long, requires = "branch_from")]
    pub(super) decay_steps: Option<u64>,
    /// The branched decay's own mixture: JSON of a mixture configuration
    /// (by, rule, max_epochs). Without it the decay keeps its parent's.
    #[arg(long, requires = "branch_from")]
    pub(super) mixture: Option<PathBuf>,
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
    let (mut branched, mut start) = (Value::Null, None);
    let resumed = match (&a.branch_from, a.resume) {
        (Some(_), _) if ckpt.exists() => return Err(invalid("the output directory holds a run: branch into a new one")),
        (Some(parent), _) => {
            let bytes = fs::read(parent)?;
            let mut loaded = load_backbone_checkpoint(&bytes)?;
            let decay = DecayData {
                selection: (!a.select.is_empty()).then(|| Selection::parse(&a.select)).transpose().map_err(|e| invalid(&e.to_string()))?,
                mixture: a.mixture.as_ref().map(|p| serde_json::from_slice::<MixtureConfig>(&fs::read(p)?).map_err(|e| invalid(&e.to_string()))).transpose()?,
            };
            let (cfg, how) = branch_onto(&loaded.config, loaded.state.step, a.decay_steps.unwrap_or(0), &decay).map_err(|e| invalid(&e))?;
            loaded.config = cfg;
            start = Some(how);
            branched = json!({"checkpoint_sha256": Digest::of(&bytes).to_hex(), "step": loaded.state.step, "mixture": how});
            Some(loaded)
        }
        (None, true) => Some(load_backbone_checkpoint(&fs::read(&ckpt)?)?),
        (None, false) => None,
    };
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
    let threads = threads_or_default(a.threads);
    let data = match (&a.data, &input, &a.cas, &cfg.mixture) {
        (Some(_), _, _, Some(_)) => return Err(invalid("a mixture mixes the branches of a token manifest: give --tokens")),
        (Some(dir), None, _, None) => Input::Stream(synthetic(dir, a.control, cfg.seed)?),
        (None, Some(input), Some(cas), None) => Input::Stream(corpus(cas, input, cfg.seed, threads, false, false)?),
        (None, Some(input), Some(cas), Some(m)) => Input::Mixed(mixed_corpus(cas, input, &m.by, cfg.seed, threads)?),
        _ => return Err(invalid("give --data, or --tokens with --cas")),
    };
    let (vocab, tokenizer) = match &data {
        Input::Stream(d) => (d.vocab, d.tokenizer),
        Input::Mixed(d) => (d.vocab, Some(d.tokenizer)),
    };
    if resumed.is_none() {
        cfg.tokenizer = tokenizer;
        cfg.corpus = input;
    }
    if cfg.backbone.vocab != vocab || cfg.tokenizer != tokenizer {
        return Err(invalid("the run's vocabulary or tokenizer differs from the data's"));
    }
    cfg.validate().map_err(|e| invalid(&e))?;
    let (layout, mut state, mixture) = match resumed {
        Some(loaded) => {
            let mixture = match (start, &data) {
                (Some(how), Input::Mixed(d)) => decay_state(&cfg, how, loaded.state.step, &d.branches, loaded.mixture).map_err(|e| invalid(&e))?,
                _ => loaded.mixture,
            };
            (loaded.layout, loaded.state, mixture)
        }
        None => {
            let layout = BackboneLayout::new(cfg.backbone.clone());
            let state = TrainState::initialized(layout.init(cfg.seed), cfg.seed);
            let windows = cfg.steps * cfg.batch_sequences as u64;
            let mixture = match (&data, &cfg.mixture) {
                (Input::Mixed(d), Some(m)) => Some(MixtureState::new(m, &d.branches, windows, cfg.backbone.ctx).map_err(|e| invalid(&e))?),
                _ => None,
            };
            (layout, state, mixture)
        }
    };
    ensure_checkpoint_room(&ckpt, layout.parameters())?;
    let mut stepper = BackboneStepper::new(a.cuda_device, &layout, cfg.optimizer, cfg.objective, cfg.micro_batch, &state)?;
    let (documents, stream_tokens) = match &data {
        Input::Stream(d) => (d.documents, d.stream.len()),
        Input::Mixed(d) => (d.branches.iter().map(|b| b.documents).sum(), d.branches.iter().map(|b| b.train.len()).sum()),
    };
    let mut run = json!({
        "format": "noetaryn.backbone-training-run",
        "format_version": 1,
        "train_config": cfg,
        "parameters": layout.parameters(),
        "documents": documents,
        "stream_tokens": stream_tokens,
        "backend": format!("cuda:{} FP32 prototype engine", a.cuda_device),
        "build_features": build_features(),
        "resumed_from_step": state.step,
    });
    if !branched.is_null() {
        run["branched_from"] = branched;
    }
    let record = match &data {
        Input::Stream(d) => d.record.clone(),
        Input::Mixed(d) => d.record.clone(),
    };
    if let (Some(fields), Value::Object(extra)) = (run.as_object_mut(), record) {
        fields.extend(extra);
    }
    write_json(&a.out.join(format!("run-from-{}.json", state.step)), &run)?;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut stderr = io::stderr();
    let stop_at = a.stop_at.unwrap_or(u64::MAX);
    let on_event = |e: &Event| {
        emit(&mut log, e)?;
        emit(&mut stderr, e)
    };
    let summary = match (&data, mixture) {
        (Input::Stream(d), _) => train_backbone(&cfg, &layout, &d.stream, &d.valid, &mut state, &mut stepper, stop_at, Some(&ckpt), on_event)?,
        (Input::Mixed(d), Some(mut m)) => train_backbone_mixed(&cfg, &layout, &d.branches, &mut m, &mut state, &mut stepper, stop_at, Some(&ckpt), on_event)?,
        (Input::Mixed(_), None) => return Err(invalid("the checkpoint keeps no mixture state")),
    };
    let mut out = serde_json::to_value(&summary).map_err(io::Error::other)?;
    out["peak_rss_bytes"] = json!(peak_rss_bytes());
    out["checkpoint_sha256"] = json!(Digest::of(&fs::read(&ckpt)?).to_hex());
    out["run"] = run;
    write_json(&a.out.join(format!("summary-{}.json", state.step)), &out)?;
    println!("{}", serde_json::to_string_pretty(&out).map_err(io::Error::other)?);
    Ok(())
}
