// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-store`: operator CLI for the NOETARYN content-addressed object
//! store and its PostgreSQL catalog. Machine-readable JSON goes to stdout,
//! diagnostics to stderr. Exit status: 0 success, 1 error, 3 integrity
//! problems found (corrupt, missing or mis-sized objects).

mod args;
mod bench;
mod commands;
mod episode_args;
mod semantic_args;
mod procedure_args;

use std::io::{self, Write};
use std::process::ExitCode;

use clap::Parser;
use serde_json::Value;

use args::*;
use commands::*;
use episode_args::EpisodeCmd;
use semantic_args::SemanticCmd;
use procedure_args::ProcedureCmd;

pub(crate) type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const EXIT_INTEGRITY: u8 = 3;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("noetaryn-store: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Res<u8> {
    match cli.command {
        Command::Cas(cmd) => cas_cmd(cmd),
        Command::Manifest(cmd) => manifest_cmd(cmd),
        Command::Catalog(cmd) => runtime()?.block_on(catalog_cmd(cmd)),
        Command::Episode(cmd) => runtime()?.block_on(episode_cmd(cmd)),
        Command::Semantic(cmd) => runtime()?.block_on(semantic_cmd(cmd)),
        Command::Procedure(cmd) => runtime()?.block_on(procedure_cmd(cmd)),
        Command::Bench(args) => bench::run(args),
    }
}

pub(crate) fn runtime() -> Res<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread().enable_all().build()?)
}

pub(crate) fn print(value: &Value) -> Res<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(out)?;
    Ok(())
}
