// SPDX-License-Identifier: Apache-2.0
//! The `acceptance-binding` command: the binding that declares a frozen
//! checkpoint to the independent evaluator's usability acceptance protocol
//! (docs/evaluation/ACCEPTANCE.md), written to standard output for
//! `noetaryn-evaluator declare-acceptance`. It names the candidate, its
//! tokenizer and the exam's size; the evaluator draws the exam from its own
//! seed and applies its fixed criteria.

use std::fs;
use std::io;
use std::path::PathBuf;

use noetaryn_eval::acceptance::{AcceptanceBinding, AcceptanceProtocol, AcceptanceSpec, ACCEPTANCE_FORMAT};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::{Digest, LocalCas};

#[derive(Debug, clap::Args)]
pub struct BindingArgs {
    /// The protocol's name.
    #[arg(long)]
    name: String,
    /// Checkpoint trained with tokenizer v2; read, never written.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Object store that holds the checkpoint's tokenizer.
    #[arg(long)]
    cas: PathBuf,
    /// JSON AcceptanceSpec: the exam's size.
    #[arg(long)]
    spec: PathBuf,
    /// The installed evaluator, whose digest the binding names.
    #[arg(long, default_value = "/usr/local/libexec/noetaryn/noetaryn-evaluator")]
    evaluator: PathBuf,
}

pub fn run(a: &BindingArgs) -> io::Result<()> {
    let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_owned());
    let spec: AcceptanceSpec = serde_json::from_slice(&fs::read(&a.spec)?).map_err(io::Error::other)?;
    let checkpoint = fs::read(&a.checkpoint)?;
    let ck = load_frozen_checkpoint(&checkpoint)?;
    let identity = ck.config.tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let ctx = ck.layout.config.ctx;
    // Each turn's prompt and answer fit the context, so this bounds the exam.
    let positions = (spec.sessions * spec.questions * ctx) as u64;
    let binding = AcceptanceBinding {
        protocol: AcceptanceProtocol {
            format: ACCEPTANCE_FORMAT.into(), format_version: 1, name: a.name.clone(),
            evaluator_sha256: Digest::of(&fs::read(&a.evaluator)?), checkpoint_sha256: Digest::of(&checkpoint),
            checkpoint_bytes: checkpoint.len() as u64, tokenizer: bpe.digest(), scoring: Scoring::Cuda,
            context_tokens: ctx, max_total_positions: positions, spec,
        },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).map_err(io::Error::other)?,
        merges: bpe.merges_bytes(),
    };
    binding.validate()?;
    println!("{}", serde_json::to_string(&binding).map_err(io::Error::other)?);
    Ok(())
}
