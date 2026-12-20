// SPDX-License-Identifier: Apache-2.0
//! `noetaryn`: the local command line over frozen NOETARYN checkpoints. It
//! runs on this machine only: it opens no network connection and never
//! writes a checkpoint.

mod commands;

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
    /// Converse with a checkpoint trained with tokenizer v2: each line read
    /// is a user turn, each line written the assistant's reply.
    Chat(commands::chat::ChatArgs),
    /// Verify and summarize an existing local conversation record without displaying its text.
    InspectConversation(commands::inspect_conversation::InspectArgs),
}

fn main() -> ExitCode {
    let result = match Cli::parse().cmd {
        Cmd::Chat(a) => commands::chat::run(&a),
        Cmd::InspectConversation(a) => commands::inspect_conversation::run(&a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn: {e}");
            ExitCode::FAILURE
        }
    }
}
