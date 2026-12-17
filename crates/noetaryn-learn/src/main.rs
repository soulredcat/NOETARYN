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
use noetaryn_learn::train::{self, load_checkpoint, peak_rss_bytes, write_atomic, TokenStream, TrainConfig, TrainState};
use noetaryn_learn::{build_features, tokenizer};
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const PROTOCOL: &str = "g1-prereg-1";

#[derive(Parser, Debug)]
#[command(name = "noetaryn-learn", version, about = "G1 from-scratch baseline research (English only, CPU)")]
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
    /// Train a model from random initialization (or resume a checkpoint).
    Train(TrainArgs),
    /// Evaluate a checkpoint, or a random-init model, on the exam.
    Evaluate {
        #[arg(long)]
        exam: PathBuf,
        #[arg(long, conflicts_with = "init_seed")]
        checkpoint: Option<PathBuf>,
        /// Evaluate the untrained model of the default config with this seed.
        #[arg(long)]
        init_seed: Option<u64>,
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
    #[arg(long)]
    threads: Option<usize>,
    /// Stop early at this step (the schedule still spans --steps).
    #[arg(long)]
    stop_at: Option<u64>,
    #[arg(long, default_value_t = 4000)]
    steps: u64,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 16)]
    grad_groups: usize,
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
    #[arg(long, default_value_t = 50)]
    log_every: u64,
    #[arg(long, default_value_t = 500)]
    eval_every: u64,
    #[arg(long, default_value_t = 500)]
    checkpoint_every: u64,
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
            model: ModelConfig { ctx: a.ctx, d_model: a.d_model, n_layer: a.layers, n_head: a.heads, d_ff: a.d_ff, ..DEFAULT_MODEL },
            seed: a.seed,
            steps: a.steps,
            batch_sequences: a.batch,
            grad_groups: a.grad_groups,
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
        "build_features": build_features(),
        "resumed_from_step": state.step,
    });
    write_json(&a.out.join(format!("run-from-{}.json", state.step)), &run)?;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(a.out.join("log.jsonl"))?;
    let mut stderr = io::stderr();
    let summary = train::train(&cfg, &layout, &stream, &valid, &mut state, threads, a.stop_at.unwrap_or(u64::MAX), Some(&ckpt), |e| {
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

fn run_verdict(runs: &Path, out: &Path) -> io::Result<()> {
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
    let verdict = decide(&inputs).map_err(invalid)?;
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
        Cmd::Evaluate { exam, checkpoint, init_seed, out, threads } => {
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
                let layout = Layout::new(DEFAULT_MODEL);
                let params = layout.init(seed);
                let metrics = evaluate(&ModelScorer { layout: &layout, params: &params }, &splits(&loaded), threads);
                (json!({"kind": "random_init", "init_seed": seed, "parameters": layout.total, "model": DEFAULT_MODEL}), metrics)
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
        Cmd::Verdict { runs, out } => run_verdict(&runs, &out)?,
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

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn-learn: {e}");
            ExitCode::FAILURE
        }
    }
}
