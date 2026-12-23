// SPDX-License-Identifier: Apache-2.0
//! `noetaryn`: the local command line over frozen NOETARYN checkpoints. It
//! uses only this machine and the local catalog, and never writes a checkpoint.

mod commands;
mod decoder;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "noetaryn", version, about = "Local conversation with a frozen NOETARYN checkpoint")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Write the binding that declares a checkpoint to the independent
    /// evaluator's usability acceptance protocol.
    AcceptanceBinding(commands::acceptance_binding::BindingArgs),
    /// Measure a checkpoint on the usability acceptance exam drawn from a
    /// chosen seed (candidate-side; the independent evaluator decides).
    AcceptanceProbe(commands::acceptance_probe::ProbeArgs),
    /// Converse with a checkpoint trained with tokenizer v2: each line read
    /// is a user turn, each line written the assistant's reply.
    Chat(commands::chat::ChatArgs),
    /// Verify and summarize an existing local conversation record without displaying its text.
    InspectConversation(commands::inspect_conversation::InspectArgs),
    /// Answer one question from stdin with explicitly selected reviewed memory and local provenance.
    Recall(commands::recall::RecallArgs),
}

fn main() -> ExitCode {
    let result = match Cli::parse().cmd {
        Cmd::AcceptanceBinding(a) => commands::acceptance_binding::run(&a),
        Cmd::AcceptanceProbe(a) => commands::acceptance_probe::run(&a),
        Cmd::Chat(a) => commands::chat::run(&a),
        Cmd::InspectConversation(a) => commands::inspect_conversation::run(&a),
        Cmd::Recall(a) => commands::recall::run(&a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn: {e}");
            ExitCode::FAILURE
        }
    }
}
