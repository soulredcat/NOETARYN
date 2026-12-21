// SPDX-License-Identifier: Apache-2.0
//! Explicit memory route and bounded local inference arguments.

use std::path::PathBuf;

use clap::{Args, Subcommand};

#[derive(Args, Debug)]
pub struct RecallArgs {
    /// Frozen tokenizer-v2 checkpoint, opened only for inference.
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// Local CAS containing the tokenizer and approved memory records.
    #[arg(long)]
    pub cas: PathBuf,
    /// Maximum working context tokens (defaults to the checkpoint capacity).
    #[arg(long)]
    pub context_tokens: Option<usize>,
    /// Maximum logical memory bytes considered for this prompt.
    #[arg(long, default_value_t = 1024 * 1024)]
    pub max_memory_bytes: u64,
    /// Maximum newly generated tokens, reserved before retrieval.
    #[arg(long, default_value_t = 256)]
    pub max_new: usize,
    /// Decoding time allowance in seconds.
    #[arg(long, default_value_t = 60.0)]
    pub max_seconds: f64,
    /// Sampling temperature; zero is greedy.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub device: usize,
    #[command(subcommand)]
    pub source: RecallSource,
}

#[derive(Debug, Subcommand)]
pub enum RecallSource {
    /// Retrieve approved episodic histories by bounded lexical relevance.
    Episodic {
        /// Search text (defaults to the question from standard input).
        #[arg(long)]
        query: Option<String>,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
        #[arg(long, default_value_t = 10)]
        top: u32,
        #[arg(long, default_value_t = 16 * 1024 * 1024)]
        max_scan_bytes: u64,
        #[arg(long, default_value_t = 1024 * 1024)]
        max_line_bytes: usize,
    },
    /// Retrieve one-hop reviewed relationships for the exact concept.
    Semantic {
        #[arg(long)]
        concept: String,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
    },
    /// Traverse explicit reviewed relationships from the exact concept.
    Associative {
        #[arg(long)]
        concept: String,
        #[arg(long, default_value_t = 3)]
        depth_limit: u32,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
    },
    /// Retrieve reviewed procedures for the exact task concept.
    Procedural {
        #[arg(long)]
        task: String,
        #[arg(long, default_value_t = 100)]
        scan_limit: u32,
    },
}
