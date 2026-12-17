// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-evaluator`: the independent evaluator's command line.
//!
//! Every command except `verify` runs as the evaluator account, normally
//! through the privilege rule installed by `tools/evaluator/install.sh`:
//! `sudo -u noetaryn-eval /usr/local/libexec/noetaryn/noetaryn-evaluator ...`.
//! Inputs arrive on standard input; outputs are signed statements on
//! standard output. No command prints exam items, seeds or the key.

mod cli;

use std::process::ExitCode;

use clap::Parser;
use noetaryn_eval::custody::{self};

fn main() -> ExitCode {
    custody::restrict_umask();
    match cli::run(cli::Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn-evaluator: {e}");
            ExitCode::FAILURE
        }
    }
}
