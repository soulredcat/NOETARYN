// SPDX-License-Identifier: Apache-2.0
//! Command-line arguments.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use noetaryn_store::Digest;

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
    /// Print the conversation score receipt schema version without accessing private state.
    ConversationVersion,
    /// Declare the B1 conversation protocol and its corpus binding (JSON on stdin).
    DeclareConversation {
        #[arg(long)]
        protocol: String,
    },
    /// Seal the examiner's privately provisioned conversation questions.
    SealConversation {
        #[arg(long)]
        protocol: String,
    },
    /// Score a frozen tokenizer v2 checkpoint on the sealed conversation exam.
    ScoreConversation {
        #[arg(long)]
        protocol: String,
        #[arg(long)]
        role: String,
        #[arg(long)]
        label: String,
    },
    /// Apply the pre-registered conversation rules once every role is scored.
    DecideConversation {
        #[arg(long)]
        protocol: String,
    },
    /// Conversation protocol status, without the private questions or answers.
    ConversationStatus {
        #[arg(long)]
        protocol: String,
    },
    /// Declare an examiner-provisioned B3 memory retrieval protocol.
    DeclareMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Seal and evaluate the private B3 memory retrieval exam once.
    ScoreMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Declare an examiner-provisioned frozen working-memory comparison.
    DeclareRetention {
        #[arg(long)]
        protocol: String,
    },
    /// Score the registered checkpoint (on stdin) on the private retention trials.
    ScoreRetention {
        #[arg(long)]
        protocol: String,
    },
    /// Declare a usability acceptance protocol (its binding on stdin; the criteria are fixed).
    DeclareAcceptance {
        #[arg(long)]
        protocol: String,
    },
    /// Seal the acceptance exam from a fresh seed and score the registered checkpoint (stdin) once.
    ScoreAcceptance {
        #[arg(long)]
        protocol: String,
    },
    /// Declare an examiner-owned catalog episodic retrieval protocol.
    DeclareCatalogMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Seal and score the examiner's private catalog retrieval exam once.
    ScoreCatalogMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Declare a frozen catalog-conditioned answer evaluation.
    DeclareCatalogRecall {
        #[arg(long)]
        protocol: String,
    },
    /// Score the registered frozen checkpoint (stdin) through catalog memory.
    ScoreCatalogRecall {
        #[arg(long)]
        protocol: String,
    },
    /// Declare an examiner-owned reviewed-graph retrieval protocol.
    DeclareSemanticMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Seal and evaluate private semantic and associative retrieval once.
    ScoreSemanticMemory {
        #[arg(long)]
        protocol: String,
    },
    /// Declare a frozen reviewed-graph answer evaluation.
    DeclareSemanticRecall {
        #[arg(long)]
        protocol: String,
    },
    /// Score the registered frozen checkpoint (stdin) using reviewed semantic context.
    ScoreSemanticRecall {
        #[arg(long)]
        protocol: String,
    },
    /// Declare an examiner-owned frozen procedural transfer comparison.
    DeclareProcedureTransfer {
        #[arg(long)]
        protocol: String,
    },
    /// Score a registered frozen checkpoint (stdin) on private procedural trials.
    ScoreProcedureTransfer {
        #[arg(long)]
        protocol: String,
    },
    /// Declare frozen persistent retention over baseline and matched growth catalogs.
    DeclarePersistentRetention {
        #[arg(long)]
        protocol: String,
    },
    /// Score one frozen checkpoint on the sealed retention snapshots.
    ScorePersistentRetention {
        #[arg(long)]
        protocol: String,
    },
    /// Every signed statement of a protocol or of a held-out pool, one per line.
    Log {
        #[arg(long, required_unless_present = "pool", conflicts_with = "pool")]
        protocol: Option<String>,
        #[arg(long)]
        pool: Option<String>,
    },
    /// Hold out documents of an unsplit pool (a pool stream on standard
    /// input, from `noetaryn-data export-pool`) with a fresh secret seed;
    /// keep their text and sign the hash of their identities.
    Holdout {
        /// Researcher's name for the held-out pool (a-z, 0-9, '-', '_').
        #[arg(long)]
        name: String,
        /// SHA-256 of the unsplit pool's manifest.
        #[arg(long)]
        pool: Digest,
        #[arg(long)]
        articles_per_million: u32,
        #[arg(long)]
        dialogues_per_million: u32,
    },
    /// Stage the non-English messages of one OpenAssistant tree file (its
    /// bytes on standard input, from `noetaryn-store cas cat`) for A1.
    AdmissionMessages {
        /// The held-out pool's name.
        #[arg(long)]
        name: String,
        /// SHA-256 of the tree file.
        #[arg(long)]
        tree: Digest,
    },
    /// Re-run the A1 admission exam (stage 6's Exit Gate) from a fresh
    /// secret seed on a training pool already checked against this pool's
    /// hold-out (a pool stream on standard input, from `noetaryn-data
    /// export-pool`); sign its report and keep the seed and per-item ledger.
    AdmissionExam {
        /// The held-out pool's name.
        #[arg(long)]
        name: String,
        /// SHA-256 of the checked training pool.
        #[arg(long)]
        train: Digest,
        /// Staged OpenAssistant tree files, in order.
        #[arg(long = "tree", required = true)]
        trees: Vec<Digest>,
    },
    /// Print the identities of a pool's held-out documents, one per line.
    HeldoutKeys {
        #[arg(long)]
        name: String,
    },
    /// Check a training pool (a pool stream on standard input) for held-out
    /// documents and their exact and near duplicates, and sign the result.
    CheckPool {
        #[arg(long)]
        name: String,
        /// SHA-256 of the training pool's manifest.
        #[arg(long)]
        train: Digest,
    },
    /// Check signed statements against an allowed-signers file (needs no
    /// evaluator state; any account can run it).
    Verify {
        #[arg(long)]
        allowed_signers: PathBuf,
        files: Vec<PathBuf>,
    },
}
