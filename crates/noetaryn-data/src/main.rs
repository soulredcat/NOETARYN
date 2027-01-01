// SPDX-License-Identifier: Apache-2.0
//! Local intake commands for an existing CAS and migrated PostgreSQL catalog,
//! and the pool stream the independent evaluator reads.

use std::io::{self, BufWriter, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_data::{fit_reference, fit_tokenizer, ingest, label_subjects, split, stage, tokenize, FitOptions, Plan, ReferenceOptions};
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
    #[command(flatten)]
    Catalog(CatalogAction),
}

/// Actions that read and publish through the PostgreSQL catalog.
#[derive(Debug, Subcommand)]
enum CatalogAction {
    /// Store the exact inputs and request review under quarantine.
    Stage(Planned),
    /// Normalize only admitted, verified CAS objects, decide every unit with
    /// the admission engine and publish an unsplit pool.
    Ingest {
        #[command(flatten)]
        planned: Planned,
        /// Digest of the admission reference manifest (`fit-reference`).
        #[arg(long)]
        reference: Digest,
    },
    /// Label every article of the plan's one Wikipedia dump with a subject of
    /// subject tree 1, from its category links, and publish the labels.
    LabelSubjects(Planned),
    /// Fit the admission engine's reference model under policy `uka-2` on a
    /// seeded sample of a training pool and publish it.
    FitReference {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        seed: u64,
        /// Documents sampled per million.
        #[arg(long)]
        per_million: u32,
    },
    /// Publish the training pool of an unsplit pool without the documents the
    /// evaluator held out (its `heldout-keys` output).
    Split {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        held_out: PathBuf,
        /// The identities are a model family's hold-out drawn on this unsplit
        /// pool of the same sources: its documents and their copies are removed.
        #[arg(long)]
        inherited: Option<Digest>,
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
        CatalogAction::Stage(p) | CatalogAction::LabelSubjects(p) | CatalogAction::Ingest { planned: p, .. } => &p.common,
        CatalogAction::Split { common, .. }
        | CatalogAction::FitReference { common, .. }
        | CatalogAction::FitTokenizer { common, .. }
        | CatalogAction::Tokenize { common, .. } => common,
    };
    let (jobs, cas) = (common.jobs, Arc::new(LocalCas::open(&common.cas, Default::default())?));
    let spec = ConnectionSpec::from_env()?;
    let mut db = Catalog::open(&spec).await?;
    Ok(match action {
        CatalogAction::Stage(p) => stage(&mut db, cas, &read_plan(p.plan)?).await?,
        CatalogAction::LabelSubjects(p) => label_subjects(&mut db, cas, read_plan(p.plan)?, jobs).await?,
        CatalogAction::Ingest { planned, reference } => ingest(&mut db, cas, read_plan(planned.plan)?, reference, jobs).await?,
        CatalogAction::FitReference { pool, seed, per_million, .. } => {
            fit_reference(&mut db, cas, pool, ReferenceOptions { seed, per_million }, jobs).await?
        }
        CatalogAction::Split { pool, held_out, inherited, .. } => {
            split(&mut db, cas, pool, String::from_utf8(read_limited(held_out, 1 << 30)?)?, inherited, jobs).await?
        }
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
        Action::Catalog(action) => run(action).await?,
    };
    let report = json!({"result": result, "seconds": start.elapsed().as_secs_f64(), "process": resource_usage()?});
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
