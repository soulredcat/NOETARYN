// SPDX-License-Identifier: Apache-2.0
//! Command-line arguments.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "noetaryn-evaluator", version, about = "Independent evaluator: hidden exams, signed scores and decisions")]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(super) cmd: Cmd,
}

#[derive(Subcommand, Debug)]
pub(super) enum Cmd {
    /// Create the signing key (once); print the allowed-signers line.
    Init,
    /// Print the allowed-signers line of the evaluator's key.
    PublicKey,
    /// Declare a protocol (JSON on standard input). It can never change.
    Declare {
        #[arg(long)]
        protocol: String,
    },
    /// Exclude a training token shard (on standard input) from the exam.
    Exclude {
        #[arg(long)]
        protocol: String,
    },
    /// Generate the hidden exam from a fresh random seed and seal it.
    Seal {
        #[arg(long)]
        protocol: String,
    },
    /// Score a frozen checkpoint (safetensors on standard input) under a role.
    Score {
        #[arg(long)]
        protocol: String,
        #[arg(long)]
        role: String,
        /// Researcher's name for the candidate (a-z, 0-9, '-', '_').
        #[arg(long)]
        label: String,
    },
    /// Apply the declared rules once every slot is scored.
    Decide {
        #[arg(long)]
        protocol: String,
    },
    /// Counts and digests of a protocol (no exam content).
    Status {
        #[arg(long)]
        protocol: String,
    },
    /// Every signed statement of a protocol, one per line.
    Log {
        #[arg(long)]
        protocol: String,
    },
    /// Check signed statements against an allowed-signers file (needs no
    /// evaluator state; any account can run it).
    Verify {
        #[arg(long)]
        allowed_signers: PathBuf,
        files: Vec<PathBuf>,
    },
}
