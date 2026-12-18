// SPDX-License-Identifier: Apache-2.0
//! Local intake commands for an existing CAS and migrated PostgreSQL catalog.

use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_data::{ingest, stage, Plan};
use noetaryn_store::platform::{parallel::available_jobs, sys::resource_usage};
use noetaryn_store::LocalCas;
use serde_json::json;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Action {
    /// Store the exact inputs and request review under quarantine.
    Stage,
    /// Normalize only admitted, verified CAS objects and publish an unsplit pool.
    Ingest,
}

#[derive(Debug, Parser)]
#[command(version, about)]
struct Cli {
    action: Action,
    #[arg(long)]
    cas: PathBuf,
    #[arg(long)]
    plan: PathBuf,
    #[arg(long, default_value_t = available_jobs())]
    jobs: usize,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Cli::parse();
    let start = Instant::now();
    let mut bytes = Vec::new();
    std::fs::File::open(args.plan)?
        .take(1_048_577)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1_048_576 {
        return Err("plan exceeds 1 MiB".into());
    }
    let plan: Plan = serde_json::from_slice(&bytes)?;
    let cas = Arc::new(LocalCas::open(args.cas, Default::default())?);
    let spec = ConnectionSpec::parse(&std::env::var("NOETARYN_PG")?)?;
    let mut db = Catalog::open(&spec).await?;
    let result = match args.action {
        Action::Stage => stage(&mut db, cas, &plan).await?,
        Action::Ingest => ingest(&mut db, cas, plan, args.jobs).await?,
    };
    let report = json!({"result": result, "seconds": start.elapsed().as_secs_f64(), "process": resource_usage()?});
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
