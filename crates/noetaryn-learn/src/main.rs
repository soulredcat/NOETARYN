// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-learn`: generate G1 data, train, evaluate and compare against
//! baselines. Every command writes JSON; nothing touches the network.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use noetaryn_learn::dataset::{self, emit, Exam};
use noetaryn_learn::eval::{evaluate, majority, ExamSplits, Metrics, ModelScorer};
use noetaryn_learn::model::{Layout, ModelConfig};
use noetaryn_learn::ngram::NGram;
use noetaryn_learn::stats::{Proportion, Spread};
use noetaryn_learn::synth::{Corpus, SplitSeeds, SynthConfig};
use noetaryn_learn::verdict::{decide, Inputs};
use noetaryn_learn::gpu::GpuStepper;
use noetaryn_learn::train::{self, load_checkpoint, peak_rss_bytes, write_atomic, Stepper, TokenStream, TrainConfig, TrainState};
use noetaryn_learn::{build_features, tokenizer};
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const PROTOCOL: &str = "g1-prereg-1";

#[derive(Parser, Debug)]
#[command(name = "noetaryn-learn", version, about = "G1 from-scratch baseline research (English only; CUDA training)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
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
    /// Train a model on the GPU from random initialization (or resume a checkpoint).
    Train(TrainArgs),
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
    /// Check the CUDA backend against the reference oracle (gradient, a short
    /// training trajectory, determinism) and measure its throughput and
    /// memory over increasing batch sizes.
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
        #[arg(long)]
        out: PathBuf,
    },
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
struct ShapeArgs {
    #[arg(long, default_value_t = 128)]
    ctx: usize,
    #[arg(long, default_value_t = 128)]
    d_model: usize,
    #[arg(long, default_value_t = 4)]
    layers: usize,
    #[arg(long, default_value_t = 4)]
    heads: usize,
    #[arg(long, default_value_t = 512)]
    d_ff: usize,
}

impl ShapeArgs {
    fn model(&self) -> ModelConfig {
        ModelConfig { ctx: self.ctx, d_model: self.d_model, n_layer: self.layers, n_head: self.heads, d_ff: self.d_ff, ..DEFAULT_MODEL }
    }
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Train on the label-shuffled control shard instead of the real one.
    #[arg(long)]
    control: bool,
    /// Continue from `<out>/checkpoint.safetensors`.
    #[arg(long)]
    resume: bool,
    /// CPU threads for validation scoring.
    #[arg(long)]
    threads: Option<usize>,
    /// Stop early at this step (the schedule still spans --steps).
    #[arg(long)]
    stop_at: Option<u64>,
    #[arg(long, default_value_t = 4000)]
    steps: u64,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 1e-3)]
    lr: f32,
    #[arg(long, default_value_t = 1e-4)]
    min_lr: f32,
    #[arg(long, default_value_t = 200)]
    warmup: u64,
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f32,
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    #[command(flatten)]
    shape: ShapeArgs,
    #[arg(long, default_value_t = 50)]
    log_every: u64,
    #[arg(long, default_value_t = 500)]
    eval_every: u64,
    #[arg(long, default_value_t = 500)]
    checkpoint_every: u64,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
}

/// Pre-registered dataset sizes (docs/G1.md).
pub const DEFAULT_SYNTH: SynthConfig = SynthConfig {
    english_train_bytes: 6_000_000,
    english_valid_documents: 300,
    english_test_documents: 1_000,
    reasoning_train_per_family: 30_000,
    reasoning_test_per_family: 1_000,
    reasoning_ood_per_family: 500,
    agreement_pairs_per_condition: 1_000,
    add_answer_lsd_first: false,
    chain_answer_trace: false,
};

/// Pre-registered model shape (docs/G1.md).
pub const DEFAULT_MODEL: ModelConfig = ModelConfig { vocab: tokenizer::VOCAB_SIZE, ctx: 128, d_model: 128, n_layer: 4, n_head: 4, d_ff: 512 };

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedFile {
    train: u64,
    valid: u64,
    test: u64,
    control: u64,
}

#[derive(Debug, Serialize)]
struct EvaluationReport {
    format: &'static str,
    format_version: u32,
    evaluation_protocol_version: &'static str,
    evaluator: &'static str,
    candidate: Value,
    exam_record_sha256: String,
    exam: dataset::DatasetRecord,
    metrics: Metrics,
    threads: usize,
    seconds: f64,
    peak_rss_bytes: Option<u64>,
    build_features: Vec<&'static str>,
}

fn threads_or_default(t: Option<usize>) -> usize {
    t.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> io::Result<T> {
    serde_json::from_slice(&fs::read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", path.display())))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(path, &bytes)
}

fn exam_report(exam_dir: &Path, candidate: Value, metrics: Metrics, threads: usize, started: Instant, exam: Exam) -> io::Result<EvaluationReport> {
    Ok(EvaluationReport {
        format: "noetaryn.g1-evaluation",
        format_version: 1,
        evaluation_protocol_version: PROTOCOL,
        evaluator: "candidate-side harness (not an independent evaluation)",
        candidate,
        exam_record_sha256: Digest::of(&fs::read(exam_dir.join("exam.json"))?).to_hex(),
        exam: exam.record,
        metrics,
        threads,
        seconds: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak_rss_bytes(),
        build_features: build_features(),
    })
}

fn splits(exam: &Exam) -> ExamSplits<'_> {
    ExamSplits {
        english_test: &exam.english_test,
        agreement: &exam.agreement,
        reasoning_test: &exam.reasoning_test,
        reasoning_ood: &exam.reasoning_ood,
    }
}

fn run_train(a: TrainArgs) -> io::Result<()> {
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
    let mut backend = GpuStepper::new(&cfg, &layout, &state, a.cuda_device)?;
    let run = json!({
        "format": "noetaryn.g1-run",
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
        "cublas_version": backend.engine().cublas_version()?,
        "gpu_engine_bytes": backend.engine().memory()?.engine_bytes,
        "build_features": build_features(),
        "resumed_from_step": state.step,
    });
    write_json(&a.out.join(format!("run-from-{}.json", state.step)), &run)?;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut stderr = io::stderr();
    let stop_at = a.stop_at.unwrap_or(u64::MAX);
    let summary = train::train(&cfg, &layout, &stream, &valid, &mut state, &mut backend, threads, stop_at, Some(&ckpt), |e| {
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

fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

fn metrics_of(report: &Value) -> io::Result<Metrics> {
    serde_json::from_value(report["metrics"].clone()).map_err(invalid)
}

fn cell(p: Option<&Proportion>) -> String {
    p.map_or_else(|| "–".to_owned(), |p| format!("{:.1} [{:.1}, {:.1}]", 100.0 * p.rate, 100.0 * p.ci95[0], 100.0 * p.ci95[1]))
}

fn run_verdict(runs: &Path, protocol: &str, out: &Path) -> io::Result<()> {
    let seeds = ["seed1", "seed2", "seed3"];
    let mut candidates = Vec::new();
    for s in seeds {
        candidates.push((s.to_owned(), metrics_of(&read_json(&runs.join(s).join("eval.json"))?)?));
    }
    let control = metrics_of(&read_json(&runs.join("control1").join("eval.json"))?)?;
    let random = metrics_of(&read_json(&runs.join("random-init-eval.json"))?)?;
    let baselines: Value = read_json(&runs.join("baselines.json"))?;
    let mut ngram = BTreeMap::new();
    for r in baselines["ngram"].as_array().into_iter().flatten() {
        let order = r["candidate"]["order"].as_u64().ok_or_else(|| invalid("n-gram report without order"))? as usize;
        ngram.insert(order, metrics_of(r)?);
    }
    let majority_iid: BTreeMap<String, Proportion> =
        serde_json::from_value(baselines["majority"]["reasoning_iid"].clone()).map_err(invalid)?;
    let majority_ood: BTreeMap<String, Proportion> =
        serde_json::from_value(baselines["majority"]["reasoning_ood"].clone()).map_err(invalid)?;
    let inputs = Inputs { candidates: candidates.clone(), control: control.clone(), ngram: ngram.clone(), majority_iid: majority_iid.clone() };
    let verdict = decide(protocol, &inputs).map_err(invalid)?;
    write_json(out, &verdict)?;

    // Results table: candidates, control and baselines side by side.
    let mut cols: Vec<(String, Option<&Metrics>)> = candidates.iter().map(|(n, m)| (n.clone(), Some(m))).collect();
    cols.push(("shuffled control".into(), Some(&control)));
    for (order, m) in &ngram {
        cols.push((format!("n-gram {order}"), Some(m)));
    }
    cols.push(("random init".into(), Some(&random)));
    cols.push(("majority".into(), None));
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "| Metric | {} |", cols.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(" | "))?;
    writeln!(stdout, "|---|{}", "---|".repeat(cols.len()))?;
    let bpb: Vec<String> = cols.iter().map(|(_, m)| m.map_or("–".to_owned(), |m| format!("{:.3}", m.english_test.bits_per_byte))).collect();
    writeln!(stdout, "| English test bits/byte | {} |", bpb.join(" | "))?;
    for cond in ["simple", "prepositional_attractor", "relative_clause_attractor"] {
        let row: Vec<String> = cols.iter().map(|(_, m)| m.map_or("–".to_owned(), |m| cell(m.agreement.get(cond)))).collect();
        writeln!(stdout, "| Agreement {cond} (%) | {} |", row.join(" | "))?;
    }
    for (split, maj) in [("IID", &majority_iid), ("OOD", &majority_ood)] {
        for fam in ["reverse", "add", "chain"] {
            let row: Vec<String> = cols
                .iter()
                .map(|(name, m)| match m {
                    Some(m) => cell(if split == "IID" { m.reasoning_iid.get(fam) } else { m.reasoning_ood.get(fam) }),
                    None if name == "majority" => cell(maj.get(fam)),
                    None => "–".to_owned(),
                })
                .collect();
            writeln!(stdout, "| Reasoning {split} {fam} exact match (%) | {} |", row.join(" | "))?;
        }
    }
    writeln!(stdout)?;
    for c in &verdict.checks {
        writeln!(stdout, "- {}: {} — {}", c.name, if c.passed { "pass" } else { "fail" }, c.detail)?;
    }
    writeln!(stdout, "- accepted: {:?}; rejected: {:?}", verdict.accepted, verdict.rejected)?;
    Ok(())
}

fn run(cli: Cli) -> io::Result<()> {
    match cli.cmd {
        Cmd::Generate { seeds, config, train_out, exam_out } => {
            let seeds: SeedFile = read_json(&seeds)?;
            let config = match config {
                Some(p) => read_json(&p)?,
                None => DEFAULT_SYNTH,
            };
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
        Cmd::GpuCheck { seed, batch, steps, bench_batches, bench_steps, device, out } => {
            let report = gpu_check::run(seed, batch, steps, &bench_batches, bench_steps, device)?;
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
        }
        Cmd::Evaluate { exam, checkpoint, init_seed, shape, out, threads } => {
            let threads = threads_or_default(threads);
            let started = Instant::now();
            let loaded = Exam::load(&exam)?;
            let (candidate, metrics) = if let Some(path) = checkpoint {
                let bytes = fs::read(&path)?;
                let ck = load_checkpoint(&bytes)?;
                let scorer = ModelScorer { layout: &ck.layout, params: &ck.state.params };
                let metrics = evaluate(&scorer, &splits(&loaded), threads);
                let candidate = json!({
                    "kind": "transformer",
                    "checkpoint_sha256": Digest::of(&bytes).to_hex(),
                    "step": ck.state.step,
                    "parameters": ck.layout.total,
                    "train_config": ck.config,
                });
                (candidate, metrics)
            } else {
                let seed = init_seed.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "give --checkpoint or --init-seed"))?;
                let model = shape.model();
                model.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                let layout = Layout::new(model);
                let params = layout.init(seed);
                let metrics = evaluate(&ModelScorer { layout: &layout, params: &params }, &splits(&loaded), threads);
                (json!({"kind": "random_init", "init_seed": seed, "parameters": layout.total, "model": model}), metrics)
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
                let metrics = evaluate(&model, &splits(&loaded), threads);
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

/// `gpu-check`: the CUDA backend against the reference oracle, then
/// throughput and memory over increasing batch sizes.
mod gpu_check {
    use std::io;
    use std::time::Instant;

    use noetaryn_learn::gpu::{GpuEngine, GpuStepper};
    use noetaryn_learn::model::Layout;
    use noetaryn_learn::reference::{self, ReferenceStepper};
    use noetaryn_learn::rng::Rng;
    use noetaryn_learn::train::{Stepper, TrainConfig, TrainState};
    use serde_json::{json, Value};

    use crate::DEFAULT_MODEL;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let diff: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
        let norm: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
        (diff / norm.max(1e-300)).sqrt()
    }

    fn config(seed: u64, batch: usize, steps: u64) -> TrainConfig {
        TrainConfig {
            model: DEFAULT_MODEL,
            seed,
            steps,
            batch_sequences: batch,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup_steps: steps.div_ceil(4),
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            log_every: 1,
            eval_every: 0,
            checkpoint_every: 0,
        }
    }

    /// Byte-valued windows from a seeded generator: the comparison needs
    /// identical inputs on both sides, not natural text.
    fn windows(rng: &mut Rng, batch: usize, span: usize) -> Vec<u32> {
        (0..batch * span).map(|_| rng.below(256) as u32).collect()
    }

    pub fn run(seed: u64, batch: usize, steps: u64, bench_batches: &[usize], bench_steps: u64, device: usize) -> io::Result<Value> {
        let span = DEFAULT_MODEL.ctx + 1;
        let tokens = |b: usize| (b * DEFAULT_MODEL.ctx) as u64;

        // 1. One batch gradient against the oracle, and GPU repeatability.
        let cfg = config(seed, batch, steps);
        let layout = Layout::new(cfg.model);
        let fresh = TrainState::fresh(&layout, seed);
        let mut data = Rng::stream(seed, "gpu-check-data");
        let batch0 = windows(&mut data, batch, span);
        let scale = 1.0 / tokens(batch) as f32;
        let (ref_nll, ref_grad) = reference::batch_gradient(&layout, &fresh.params, &batch0, scale);
        let mut engine = GpuEngine::new(&layout, batch, &fresh, device)?;
        let gpu_nll = engine.gradients(&batch0, scale)?;
        let gpu_grad = engine.gradient_host()?;
        engine.gradients(&batch0, scale)?;
        let repeat_identical = engine.gradient_host()? == gpu_grad;
        let worst = layout
            .tensors
            .iter()
            .map(|t| (t.name.clone(), rel_l2(&gpu_grad[t.offset..t.offset + t.len()], &ref_grad[t.offset..t.offset + t.len()])))
            .fold((String::new(), 0f64), |a, b| if b.1 > a.1 { b } else { a });
        let cublas_version = engine.cublas_version()?;
        drop(engine);

        // 2. A short trajectory (gradients and AdamW) from the same state and data.
        let batches: Vec<Vec<u32>> = (0..steps).map(|_| windows(&mut data, batch, span)).collect();
        let trajectory = |stepper: &mut dyn Stepper| -> io::Result<(TrainState, Vec<f64>)> {
            let mut state = fresh.clone();
            let mut losses = Vec::new();
            for w in &batches {
                let lr = cfg.lr_at(state.step);
                let (nll, _) = stepper.step(w, &mut state, lr)?;
                losses.push(nll / tokens(batch) as f64);
                state.step += 1;
            }
            stepper.sync(&mut state)?;
            Ok((state, losses))
        };
        let (ref_state, ref_losses) = trajectory(&mut ReferenceStepper::new(&cfg, &layout))?;
        let (gpu_state, gpu_losses) = trajectory(&mut GpuStepper::new(&cfg, &layout, &fresh, device)?)?;
        let max_loss_diff = ref_losses.iter().zip(&gpu_losses).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);

        // 3. Throughput and memory over increasing batch sizes.
        let mut bench = Vec::new();
        for &b in bench_batches {
            let cfg_b = config(seed, b, bench_steps + 3);
            let mut state = TrainState::fresh(&layout, seed);
            let mut stepper = match GpuStepper::new(&cfg_b, &layout, &state, device) {
                Ok(s) => s,
                Err(e) => {
                    bench.push(json!({"batch": b, "error": e.to_string()}));
                    break;
                }
            };
            let memory = stepper.engine().memory()?;
            let batch_windows = windows(&mut data, b, span);
            let mut timed = 0f64;
            for i in 0..bench_steps + 3 {
                let started = Instant::now();
                let lr = cfg_b.lr_at(state.step);
                stepper.step(&batch_windows, &mut state, lr)?;
                state.step += 1;
                if i >= 3 {
                    timed += started.elapsed().as_secs_f64();
                }
            }
            bench.push(json!({
                "batch": b,
                "tokens_per_second": (tokens(b) * bench_steps) as f64 / timed,
                "seconds_per_step": timed / bench_steps as f64,
                "engine_bytes": memory.engine_bytes,
                "device_free_bytes_after_alloc": memory.device_free_bytes,
            }));
        }

        Ok(json!({
            "format": "noetaryn.gpu-check",
            "format_version": 2,
            "model": cfg.model,
            "parameters": layout.total,
            "cublas_version": cublas_version,
            "gradient": {
                "batch": batch,
                "nll_relative_difference": (gpu_nll - ref_nll).abs() / ref_nll,
                "relative_l2_error": rel_l2(&gpu_grad, &ref_grad),
                "worst_tensor": worst.0,
                "worst_tensor_relative_l2_error": worst.1,
                "repeat_bitwise_identical": repeat_identical,
            },
            "trajectory": {
                "steps": steps,
                "batch": batch,
                "final_loss_reference": ref_losses.last(),
                "final_loss_gpu": gpu_losses.last(),
                "max_abs_loss_difference": max_loss_diff,
                "final_params_relative_l2_difference": rel_l2(&gpu_state.params, &ref_state.params),
            },
            "throughput": bench,
        }))
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn-learn: {e}");
            ExitCode::FAILURE
        }
    }
}
