// SPDX-License-Identifier: Apache-2.0
//! Local intake commands for an existing CAS and migrated PostgreSQL catalog,
//! and the pool stream the independent evaluator reads.

use std::io::{self, BufWriter, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_data::{admission_exam, fit_tokenizer, ingest, split, stage, tokenize, FitOptions, Plan};
use noetaryn_store::platform::{parallel::available_jobs, sys::resource_usage};
use noetaryn_store::{Digest, LocalCas};
use noetaryn_tokenizer::bpe::VOCAB_SIZE;
use serde_json::json;

#[derive(Debug, Subcommand)]
enum Action {
    /// Write a pool to standard output as a verified pool stream, for the
    /// independent evaluator (`holdout`, `check-pool`). Needs no catalog.
    ExportPool {
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        pool: Digest,
    },
    /// Run the A1 admission exam (docs/experiments/A1.md) on a training pool
    /// and the staged OpenAssistant trees. Needs no catalog.
    AdmissionExam {
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        pool: Digest,
        #[arg(long, num_args = 1..)]
        trees: Vec<Digest>,
        /// A file holding the private seed as a decimal integer.
        #[arg(long)]
        seed_file: PathBuf,
        /// Where the per-item ledger is written; the file must not exist.
        #[arg(long)]
        ledger: PathBuf,
    },
    #[command(flatten)]
    Catalog(CatalogAction),
}

/// Actions that read and publish through the PostgreSQL catalog.
#[derive(Debug, Subcommand)]
enum CatalogAction {
    /// Store the exact inputs and request review under quarantine.
    Stage(Planned),
    /// Normalize only admitted, verified CAS objects and publish an unsplit pool.
    Ingest(Planned),
    /// Publish the training pool of an unsplit pool without the documents the
    /// evaluator held out (its `heldout-keys` output).
    Split {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        held_out: PathBuf,
    },
    /// Fit tokenizer v2 on a seeded sample of a training pool and publish it.
    FitTokenizer {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        seed: u64,
        /// Documents sampled per million.
        #[arg(long)]
        per_million: u32,
        #[arg(long, default_value_t = VOCAB_SIZE)]
        vocab_size: u32,
    },
    /// Encode a training pool with a published tokenizer v2 into token shards.
    Tokenize {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        /// Digest of the tokenizer manifest.
        #[arg(long)]
        tokenizer: Digest,
    },
}

#[derive(Debug, Args)]
struct Common {
    #[arg(long)]
    cas: PathBuf,
    #[arg(long, default_value_t = available_jobs())]
    jobs: usize,
}

#[derive(Debug, Args)]
struct Planned {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    plan: PathBuf,
}

#[derive(Debug, Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn read_limited(path: PathBuf, limit: u64) -> Res<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(&path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(format!("{} exceeds {limit} bytes", path.display()).into());
    }
    Ok(bytes)
}

fn read_plan(path: PathBuf) -> Res<Plan> {
    Ok(serde_json::from_slice(&read_limited(path, 1 << 20)?)?)
}

fn export_pool(cas: &PathBuf, pool: &Digest, start: Instant) -> Res<()> {
    let cas = LocalCas::open(cas, Default::default())?;
    let counts = noetaryn_text::write_pool(&cas, pool, &mut BufWriter::with_capacity(1 << 20, io::stdout().lock()))?;
    let report = json!({"pool": pool, "stream": counts, "seconds": start.elapsed().as_secs_f64()});
    serde_json::to_writer_pretty(io::stderr().lock(), &report)?;
    eprintln!();
    Ok(())
}

async fn run(action: CatalogAction) -> Res<serde_json::Value> {
    let common = match &action {
        CatalogAction::Stage(p) | CatalogAction::Ingest(p) => &p.common,
        CatalogAction::Split { common, .. } | CatalogAction::FitTokenizer { common, .. } | CatalogAction::Tokenize { common, .. } => common,
    };
    let (jobs, cas) = (common.jobs, Arc::new(LocalCas::open(&common.cas, Default::default())?));
    let spec = ConnectionSpec::from_env()?;
    let mut db = Catalog::open(&spec).await?;
    Ok(match action {
        CatalogAction::Stage(p) => stage(&mut db, cas, &read_plan(p.plan)?).await?,
        CatalogAction::Ingest(p) => ingest(&mut db, cas, read_plan(p.plan)?, jobs).await?,
        CatalogAction::Split { pool, held_out, .. } => split(&mut db, cas, pool, String::from_utf8(read_limited(held_out, 1 << 30)?)?, jobs).await?,
        CatalogAction::FitTokenizer { pool, seed, per_million, vocab_size, .. } => {
            fit_tokenizer(&mut db, cas, pool, FitOptions { seed, per_million, vocab_size }, jobs).await?
        }
        CatalogAction::Tokenize { pool, tokenizer, .. } => tokenize(&mut db, cas, pool, tokenizer, jobs).await?,
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Res<()> {
    let start = Instant::now();
    let result = match Cli::parse().action {
        Action::ExportPool { cas, pool } => return export_pool(&cas, &pool, start),
        Action::AdmissionExam { cas, pool, trees, seed_file, ledger } => {
            let seed = String::from_utf8(read_limited(seed_file, 64)?)?.trim().parse()?;
            admission_exam(&LocalCas::open(&cas, Default::default())?, pool, &trees, seed, &ledger)?
        }
        Action::Catalog(action) => run(action).await?,
    };
    let report = json!({"result": result, "seconds": start.elapsed().as_secs_f64(), "process": resource_usage()?});
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
