// SPDX-License-Identifier: Apache-2.0
//! Command-line arguments.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use noetaryn_learn::model::{ModelConfig, Steps};
use noetaryn_store::Digest;

use super::*;

#[derive(Parser, Debug)]
#[command(name = "noetaryn-learn", version, about = "G1 from-scratch baseline research (English only; CUDA training)")]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(super) cmd: Cmd,
}

#[derive(Subcommand, Debug)]
pub(super) enum Cmd {
    /// Generate the synthetic dataset into separate training and exam directories.
    Generate {
        /// JSON file {"train","valid","test","control"} of u64 seeds (keep private).
        #[arg(long)]
        seeds: PathBuf,
        /// Optional JSON SynthConfig; the pre-registered sizes are the default.
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        train_out: PathBuf,
        #[arg(long)]
        exam_out: PathBuf,
    },
    /// Generate the working-state gate's training directory.
    GateData {
        /// JSON file {"train","control"} of u64 seeds (keep private).
        #[arg(long)]
        seeds: PathBuf,
        /// JSON WorkingStateData.
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate grounded conversations for language training.
    GroundedData {
        /// JSON file {"train"} with a u64 seed (keep private).
        #[arg(long)]
        seed: PathBuf,
        /// JSON GroundedData.
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Train a model on the GPU from random initialization (or resume a checkpoint).
    Train(TrainArgs),
    /// Verify every tensor of a local training checkpoint and report its identity.
    InspectCheckpoint {
        #[arg(long)]
        checkpoint: PathBuf,
    },
    /// Measure the admitted dialogue window and target counts without training.
    InspectDialogue {
        #[arg(long)]
        tokens: Digest,
        #[arg(long)]
        cas: PathBuf,
        /// Branches of the knowledge tree, as in `train --select`.
        #[arg(long = "select", value_name = "FACET=VALUES")]
        select: Vec<String>,
        #[arg(long, default_value_t = 1024)]
        ctx: usize,
        #[arg(long, default_value_t = 1000)]
        valid_per_million: u32,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Score the checkpoint's pinned internal corpus validation split without updating weights.
    ValidateCorpus {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        cas: PathBuf,
        /// Score this token manifest's split instead (same tokenizer).
        #[arg(long)]
        tokens: Option<Digest>,
        /// Branches of that manifest's knowledge tree, as in `train --select`.
        #[arg(long = "select", value_name = "FACET=VALUES", requires = "tokens")]
        select: Vec<String>,
        #[arg(long, requires = "tokens", default_value_t = 1000)]
        valid_per_million: u32,
        /// Score only assistant answer targets and bytes on the dialogue split.
        #[arg(long)]
        assistant_only: bool,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Evaluate a checkpoint, or a random-init model, on the exam.
    Evaluate {
        #[arg(long)]
        exam: PathBuf,
        #[arg(long, conflicts_with = "init_seed")]
        checkpoint: Option<PathBuf>,
        /// Evaluate the untrained model with this seed (shape from the
        /// model options, default: the G1 model).
        #[arg(long)]
        init_seed: Option<u64>,
        #[command(flatten)]
        shape: ShapeArgs,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        /// CUDA device ordinal that scores the model.
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Length probe of chain lookup on fresh seeded chains (a development
    /// diagnostic; experiments are decided by the independent evaluator).
    ProbeChains {
        #[arg(long)]
        checkpoint: PathBuf,
        /// How the checkpoint writes chain answers.
        #[arg(long, value_enum)]
        answer: super::probe::ChainAnswer,
        #[arg(long, default_value = "400")]
        items: std::num::NonZeroUsize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// CUDA device ordinal that decodes.
        #[arg(long, default_value_t = 0)]
        device: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Majority-answer and n-gram baselines on the exam.
    Baselines {
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        exam: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "3,6")]
        orders: Vec<usize>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Apply the pre-registered decision rules to a finished protocol run
    /// and print the results table (Markdown).
    Verdict {
        /// The protocol's runs directory (seed1..3, control1, baselines).
        #[arg(long)]
        runs: PathBuf,
        /// The registered protocol whose runs these are (G1 decision rules).
        #[arg(long, default_value = "g1-prereg-1")]
        protocol: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Check the CUDA engine against the reference oracle (gradient, a short
    /// training trajectory, determinism) and GPU evaluation against the CPU
    /// scorer, and measure training throughput and memory over increasing
    /// batch sizes.
    GpuCheck {
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Batch for the gradient and trajectory comparison.
        #[arg(long, default_value_t = 32)]
        batch: usize,
        /// Steps of the CPU/GPU trajectory comparison.
        #[arg(long, default_value_t = 20)]
        steps: u64,
        #[arg(long, value_delimiter = ',', default_value = "32,64,128,256,512,1024")]
        bench_batches: Vec<usize>,
        #[arg(long, default_value_t = 30)]
        bench_steps: u64,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Model shape checked and measured (default: the G1 model).
        #[command(flatten)]
        shape: ShapeArgs,
        /// Measure assistant-answer loss masking with generated target windows.
        #[arg(long, conflicts_with = "packed_targets")]
        masked_targets: bool,
        /// Measure packed windows with independent relative positions and attention.
        #[arg(long)]
        packed_targets: bool,
        /// Reserve a pinned number of simultaneous validation sequences during measurement.
        #[arg(long)]
        validation_sequences: Option<usize>,
        /// Vocabulary size (257: tokenizer v1; 32768: tokenizer v2).
        #[arg(long, default_value_t = 257)]
        vocab: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Qualify the backbone's CPU reference on a declared shape: gradient
    /// against finite differences on every CPU core, tensor by tensor, and
    /// with isolated steps and byte tokens step invariance (BACKBONE.md).
    BackboneCheck(BackboneCheckArgs),
    /// Measure the reference's own conditioning on a declared shape: the
    /// sensitivity of its objective and gradient to relative roundoff of
    /// the parameters, and the Gated DeltaNet-2 readouts below ε.
    BackboneConditioning(conditioning::ConditioningArgs),
    /// Train the backbone on the CUDA engine from a run configuration, with
    /// validation and resumable checkpoints.
    BackboneTrain(BackboneTrainArgs),
    /// Profile training steps of a run configuration on the CUDA engine:
    /// step throughput, the update's time, and each kernel's time
    /// (ADR-035). The report holds hardware measurements: keep it private.
    BackboneProfile(BackboneProfileArgs),
    /// Mean, deviation and range of evaluation metrics across runs.
    Summarize {
        #[arg(long = "eval", required = true)]
        evals: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
}

/// Model shape; the defaults are the registered G1 model.
#[derive(Args, Debug, Clone, Copy)]
pub(super) struct ShapeArgs {
    #[arg(long, default_value_t = 128)]
    pub(super) ctx: usize,
    #[arg(long, default_value_t = 128)]
    pub(super) d_model: usize,
    #[arg(long, default_value_t = 4)]
    pub(super) layers: usize,
    #[arg(long, default_value_t = 4)]
    pub(super) heads: usize,
    #[arg(long, default_value_t = 512)]
    pub(super) d_ff: usize,
    /// What the steps of a lookup trace attend to: shared or isolated (model/steps.rs).
    #[arg(long, default_value = "shared")]
    pub(super) trace_steps: Steps,
}

impl ShapeArgs {
    pub(super) fn model(&self) -> ModelConfig {
        ModelConfig { ctx: self.ctx, d_model: self.d_model, n_layer: self.layers, n_head: self.heads, d_ff: self.d_ff, steps: self.trace_steps, ..DEFAULT_MODEL }
    }
}

#[derive(Args, Debug)]
pub(super) struct BackboneProfileArgs {
    /// JSON run configuration, as for `backbone-train`.
    #[arg(long)]
    pub(super) config: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub(super) cuda_device: usize,
    /// Timed steps after one warm-up step.
    #[arg(long, default_value_t = 3)]
    pub(super) steps: usize,
    #[arg(long)]
    pub(super) out: PathBuf,
}

#[derive(Args, Debug)]
pub(super) struct BackboneCheckArgs {
    /// JSON backbone configuration.
    #[arg(long)]
    pub(super) config: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub(super) seed: u64,
    /// Coordinates probed per tensor.
    #[arg(long, default_value_t = 4)]
    pub(super) probes: usize,
    /// Relative finite-difference step.
    #[arg(long, default_value_t = 1e-6)]
    pub(super) step: f64,
    /// Noise added to the initialization so every path carries gradient.
    #[arg(long, default_value_t = 0.1)]
    pub(super) noise: f64,
    /// Exit-entropy weight of the objective.
    #[arg(long, default_value_t = 0.1)]
    pub(super) entropy: f64,
    /// Deep-supervision weight of the objective.
    #[arg(long, default_value_t = 0.3)]
    pub(super) deep_supervision: f64,
    /// CUDA device on which the GPU paths are compared with the reference
    /// (the engine, its inference under the exit rule, and the Muon/AdamW
    /// update); without it the check runs on the CPU only.
    #[arg(long)]
    pub(super) device: Option<usize>,
    #[arg(long)]
    pub(super) out: PathBuf,
}
