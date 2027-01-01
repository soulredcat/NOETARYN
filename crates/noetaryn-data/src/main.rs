// SPDX-License-Identifier: Apache-2.0
//! Local intake commands for an existing CAS and migrated PostgreSQL catalog,
//! and the pool stream the independent evaluator reads.

use std::io::{self, BufWriter, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_data::{fit_bootstrap_reference, fit_placer, fit_reference, fit_tokenizer, ingest, label_subjects, split, stage, tokenize, FitOptions, Plan, PlacerOptions, ReferenceOptions};
use noetaryn_store::platform::sys::resource_usage;
use noetaryn_store::{Digest, LocalCas};
use serde_json::json;

mod args;

use args::{Action, CatalogAction, Cli};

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
        | CatalogAction::FitPlacer { common, .. }
        | CatalogAction::Tokenize { common, .. } => common,
    };
    let (jobs, cas) = (common.jobs, Arc::new(LocalCas::open(&common.cas, Default::default())?));
    let spec = ConnectionSpec::from_env()?;
    let mut db = Catalog::open(&spec).await?;
    Ok(match action {
        CatalogAction::Stage(p) => stage(&mut db, cas, &read_plan(p.plan)?).await?,
        CatalogAction::LabelSubjects(p) => label_subjects(&mut db, cas, read_plan(p.plan)?, jobs).await?,
        CatalogAction::Ingest { planned, reference } => ingest(&mut db, cas, read_plan(planned.plan)?, reference, jobs).await?,
        CatalogAction::FitReference { pool, plan, seed, per_million, .. } => {
            let o = ReferenceOptions { seed, per_million };
            match (pool, plan) {
                (Some(pool), _) => fit_reference(&mut db, cas, pool, o, jobs).await?,
                (None, Some(plan)) => fit_bootstrap_reference(&mut db, cas, read_plan(plan)?, o, jobs).await?,
                (None, None) => return Err("a pool or a plan is required".into()),
            }
        }
        CatalogAction::Split { pool, held_out, inherited, .. } => {
            split(&mut db, cas, pool, String::from_utf8(read_limited(held_out, 1 << 30)?)?, inherited, jobs).await?
        }
        CatalogAction::FitTokenizer { pool, seed, per_million, vocab_size, .. } => {
            fit_tokenizer(&mut db, cas, pool, FitOptions { seed, per_million, vocab_size }, jobs).await?
        }
        CatalogAction::FitPlacer { labels, pool, seed, per_subject, calibration, buckets, .. } => {
            fit_placer(&mut db, cas, labels, pool, PlacerOptions { seed, per_subject, calibration, buckets }, jobs).await?
        }
        CatalogAction::Tokenize { pool, tokenizer, placement, .. } => tokenize(&mut db, cas, pool, tokenizer, placement, jobs).await?,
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
