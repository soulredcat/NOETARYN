// SPDX-License-Identifier: Apache-2.0
//! The arguments of the `noetaryn-data` commands.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::VOCAB_SIZE;

#[derive(Debug, Subcommand)]
pub(crate) enum Action {
    /// Write a pool to standard output as a verified pool stream, for the
    /// independent evaluator (`holdout`, `check-pool`). Needs no catalog.
    ExportPool {
        #[arg(long)]
        cas: PathBuf,
        #[arg(long)]
        pool: Digest,
    },
    #[command(flatten)]
    Catalog(CatalogAction),
}

/// Actions that read and publish through the PostgreSQL catalog.
#[derive(Debug, Subcommand)]
pub(crate) enum CatalogAction {
    /// Store the exact inputs and request review under quarantine.
    Stage(Planned),
    /// Normalize only admitted, verified CAS objects, decide every unit with
    /// the admission engine and publish an unsplit pool.
    Ingest {
        #[command(flatten)]
        planned: Planned,
        /// Digest of the admission reference manifest (`fit-reference`).
        #[arg(long)]
        reference: Digest,
    },
    /// Label every article of the plan's one Wikipedia dump with a subject of
    /// subject tree 1, from its category links, and publish the labels.
    LabelSubjects(Planned),
    /// Fit the admission engine's reference model under policy `uka-2` on a
    /// seeded sample of a training pool and publish it. A catalog's first
    /// reference is fitted on the reviewed raw sources of a plan instead.
    FitReference {
        #[command(flatten)]
        common: Common,
        #[arg(long, required_unless_present = "plan", conflicts_with = "plan")]
        pool: Option<Digest>,
        /// A staged and reviewed plan whose raw sources give the sample.
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        seed: u64,
        /// Documents sampled per million.
        #[arg(long)]
        per_million: u32,
    },
    /// Publish the training pool of an unsplit pool without the documents the
    /// evaluator held out (its `heldout-keys` output).
    Split {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        held_out: PathBuf,
        /// The identities are a model family's hold-out drawn on this unsplit
        /// pool of the same sources: its documents and their copies are removed.
        #[arg(long)]
        inherited: Option<Digest>,
    },
    /// Fit tokenizer v2 on a seeded sample of a training pool and publish it.
    FitTokenizer {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        seed: u64,
        /// Documents sampled per million.
        #[arg(long)]
        per_million: u32,
        #[arg(long, default_value_t = VOCAB_SIZE)]
        vocab_size: u32,
    },
    /// Fit the subject placer of a training pool on the labeled documents of
    /// a labels manifest, certify its threshold and publish the placement.
    FitPlacer {
        #[command(flatten)]
        common: Common,
        /// Digest of the labels manifest (`label-subjects`).
        #[arg(long)]
        labels: Digest,
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 5000)]
        per_subject: usize,
        #[arg(long, default_value_t = 100_000)]
        calibration: usize,
        #[arg(long, default_value_t = 1 << 18)]
        buckets: u32,
    },
    /// Encode a training pool with a published tokenizer v2 into token shards.
    Tokenize {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: Digest,
        /// Digest of the tokenizer manifest.
        #[arg(long)]
        tokenizer: Digest,
        /// Digest of a placement manifest (`fit-placer`) that places the
        /// documents by subject.
        #[arg(long)]
        placement: Option<Digest>,
    },
}

#[derive(Debug, Args)]
pub(crate) struct Common {
    #[arg(long)]
    pub cas: PathBuf,
    #[arg(long, default_value_t = available_jobs())]
    pub jobs: usize,
}

#[derive(Debug, Args)]
pub(crate) struct Planned {
    #[command(flatten)]
    pub common: Common,
    #[arg(long)]
    pub plan: PathBuf,
}

#[derive(Debug, Parser)]
#[command(version, about)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub action: Action,
}
