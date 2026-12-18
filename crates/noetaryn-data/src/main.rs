// SPDX-License-Identifier: Apache-2.0
//! Local intake commands for an existing CAS and migrated PostgreSQL catalog.

use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_data::{fit_tokenizer, ingest, stage, tokenize, FitOptions, Plan};
use noetaryn_store::platform::{parallel::available_jobs, sys::resource_usage};
use noetaryn_store::{Digest, LocalCas};
use noetaryn_tokenizer::bpe::VOCAB_SIZE;
use serde_json::json;

#[derive(Debug, Subcommand)]
enum Action {
    /// Store the exact inputs and request review under quarantine.
    Stage(Planned),
    /// Normalize only admitted, verified CAS objects and publish an unsplit pool.
    Ingest(Planned),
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

fn read_plan(path: PathBuf) -> Result<Plan, Box<dyn std::error::Error + Send + Sync>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(1_048_577).read_to_end(&mut bytes)?;
    if bytes.len() > 1_048_576 {
        return Err("plan exceeds 1 MiB".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let start = Instant::now();
    let action = Cli::parse().action;
    let common = match &action {
        Action::Stage(p) | Action::Ingest(p) => &p.common,
        Action::FitTokenizer { common, .. } | Action::Tokenize { common, .. } => common,
    };
    let (jobs, cas) = (common.jobs, Arc::new(LocalCas::open(&common.cas, Default::default())?));
    let spec = ConnectionSpec::parse(&std::env::var("NOETARYN_PG")?)?;
    let mut db = Catalog::open(&spec).await?;
    let result = match action {
        Action::Stage(p) => stage(&mut db, cas, &read_plan(p.plan)?).await?,
        Action::Ingest(p) => ingest(&mut db, cas, read_plan(p.plan)?, jobs).await?,
        Action::FitTokenizer { pool, seed, per_million, vocab_size, .. } => {
            fit_tokenizer(&mut db, cas, pool, FitOptions { seed, per_million, vocab_size }, jobs).await?
        }
        Action::Tokenize { pool, tokenizer, .. } => tokenize(&mut db, cas, pool, tokenizer, jobs).await?,
    };
    let report = json!({"result": result, "seconds": start.elapsed().as_secs_f64(), "process": resource_usage()?});
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
