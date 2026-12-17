// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-learn`: generate G1 data, train, evaluate and compare against
//! baselines. Every command writes JSON; nothing touches the network.

mod cli;

use std::process::ExitCode;

use clap::Parser;

fn main() -> ExitCode {
    match cli::run(cli::Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn-learn: {e}");
            ExitCode::FAILURE
        }
    }
}
