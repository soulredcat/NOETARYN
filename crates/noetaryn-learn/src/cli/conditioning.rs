// SPDX-License-Identifier: Apache-2.0
//! `backbone-conditioning`: the reference's own conditioning on a declared
//! backbone shape (old-issue-17; docs/architecture/BACKBONE.md, "Engine
//! qualification"). It reports how far the objective and each tensor's
//! gradient move under relative roundoff of the parameters, of all tensors
//! or of one group, and the census of Gated DeltaNet-2 readouts below the
//! output normalization's ε. The parameters are an initialization with
//! noise on random windows, or a backbone checkpoint on windows of its
//! training data. CPU only.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use noetaryn_learn::backbone::{conditioning, sensitivity, BackboneConfig, BackboneLayout, Objective, Perturbation};
use noetaryn_learn::corpus::dataset;
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::training::backbone::load_backbone_checkpoint;
use noetaryn_learn::training::TokenStream;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::*;

#[derive(Args, Debug)]
#[group(id = "source", required = true, args = ["config", "checkpoint"])]
pub(super) struct ConditioningArgs {
    /// JSON backbone configuration, initialized with --seed and --noise.
    #[arg(long)]
    pub(super) config: Option<PathBuf>,
    /// A backbone checkpoint, measured under its own objective.
    #[arg(long, requires = "data")]
    pub(super) checkpoint: Option<PathBuf>,
    /// The synthetic dataset whose training shard gives the windows of a
    /// checkpoint.
    #[arg(long, requires = "checkpoint")]
    pub(super) data: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    pub(super) seed: u64,
    /// Noise added to the initialization of --config, as in backbone-check.
    #[arg(long, default_value_t = 0.1)]
    pub(super) noise: f64,
    /// Random windows of ctx + 1 tokens whose gradients are summed, and as
    /// many others for the sampling noise.
    #[arg(long, default_value_t = 4)]
    pub(super) windows: usize,
    #[arg(long, default_value_t = 4)]
    pub(super) perturbations: usize,
    /// Relative roundoff of a perturbation: 6e-8 is FP32's unit roundoff,
    /// 3.9e-3 BF16's.
    #[arg(long, default_value_t = 6e-8)]
    pub(super) roundoff: f64,
    /// Perturb only the tensors whose names contain this, such as `.delta.`.
    #[arg(long)]
    pub(super) group: Option<String>,
    /// The objective of --config; a checkpoint keeps its own.
    #[arg(long, default_value_t = 0.1)]
    pub(super) entropy: f64,
    #[arg(long, default_value_t = 0.3)]
    pub(super) deep_supervision: f64,
    #[arg(long)]
    pub(super) threads: Option<usize>,
    #[arg(long)]
    pub(super) out: PathBuf,
}

/// The parameters, objective and windows of the measurement, with what
/// the report says about their source.
struct Source {
    layout: BackboneLayout,
    params: Vec<f32>,
    weights: Objective,
    windows: Vec<Vec<u32>>,
    others: Vec<Vec<u32>>,
    record: Value,
}

fn source(a: &ConditioningArgs) -> io::Result<Source> {
    let mut rng = Rng::stream(a.seed, "backbone-conditioning-windows");
    if let (Some(checkpoint), Some(data)) = (&a.checkpoint, &a.data) {
        let bytes = fs::read(checkpoint)?;
        let digest = Digest::of(&bytes);
        let loaded = load_backbone_checkpoint(&bytes)?;
        let ctx = loaded.layout.config.ctx;
        let stream = TokenStream::pack(dataset::read_shard_documents(&data.join("train.ntks"))?, a.seed);
        if stream.len() <= ctx + 1 {
            return Err(invalid(format!("{}: the training shard is shorter than one window", data.display())));
        }
        let mut windows: Vec<Vec<u32>> = (0..2 * a.windows)
            .map(|_| {
                let mut w = Vec::with_capacity(ctx + 1);
                stream.window(rng.index(stream.len() - ctx), ctx + 1, &mut w);
                w
            })
            .collect();
        let record = json!({"checkpoint_sha256": digest.to_hex(), "step": loaded.state.step, "data": data});
        let others = windows.split_off(a.windows);
        return Ok(Source { weights: loaded.config.objective, params: loaded.state.params, layout: loaded.layout, windows, others, record });
    }
    let path = a.config.as_ref().ok_or_else(|| invalid("--config or --checkpoint is required"))?;
    let config: BackboneConfig = read_json(path)?;
    config.validate().map_err(invalid)?;
    let layout = BackboneLayout::new(config.clone());
    let mut params = layout.init(a.seed);
    layout.perturb(&mut params, &mut rng, a.noise);
    let mut windows: Vec<Vec<u32>> = (0..2 * a.windows).map(|_| (0..=config.ctx).map(|_| rng.below(config.vocab as u64) as u32).collect()).collect();
    let others = windows.split_off(a.windows);
    let weights = Objective { entropy: a.entropy, deep_supervision: a.deep_supervision };
    Ok(Source { layout, params, weights, windows, others, record: json!({"config": config, "noise": a.noise}) })
}

pub(super) fn run(a: ConditioningArgs) -> io::Result<()> {
    let started = Instant::now();
    let s = source(&a)?;
    let (draw, threads) = (Perturbation { roundoff: a.roundoff, group: a.group.as_deref(), draws: a.perturbations, seed: a.seed }, threads_or_default(a.threads));
    let measured = sensitivity(&s.layout, &s.params, (&s.windows, &s.others), s.weights, draw, threads);
    let report = conditioning(&s.layout, &s.params, &s.windows, &measured, draw, threads);
    let parameters = s.layout.parameters();
    write_json(&a.out, &json!({"source": s.record, "parameters": parameters, "seed": a.seed, "windows": a.windows, "conditioning": report, "seconds": started.elapsed().as_secs_f64()}))
}
