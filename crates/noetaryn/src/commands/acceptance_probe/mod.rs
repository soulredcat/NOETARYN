// SPDX-License-Identifier: Apache-2.0
//! The `acceptance-probe` command: the usability acceptance exam of
//! docs/evaluation/ACCEPTANCE.md, decoded by a frozen checkpoint of either
//! family and judged by the acceptance library. With `--gate` it is the
//! chat's acceptance gate: the exam is the fixed `GATE_SPEC` drawn from the
//! candidate's own identity, the candidate must be NOE's backbone
//! (ADR-044), and the command fails when a criterion fails. Without it the
//! researcher chooses the exam's seed and size, and the measurement decides
//! nothing.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use noetaryn_eval::acceptance::{acceptance_failures, draw_acceptance, gate_seed, observe_acceptance, AcceptanceExam, AcceptanceMetrics, AcceptanceSpec, JudgedTurn, GATE_SPEC};
use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::evaluation::candidate::{Candidate, BACKBONE_DEVICE_SEQUENCES};
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::{Digest, LocalCas};
use noetaryn_tokenizer::bpe::{Bpe, END_OF_TURN};
use serde_json::json;

#[derive(Debug, clap::Args)]
pub struct ProbeArgs {
    /// Checkpoint of either family trained with tokenizer v2; read, never
    /// written.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Object store that holds the checkpoint's tokenizer.
    #[arg(long)]
    cas: PathBuf,
    /// JSON AcceptanceSpec. The gate's exam is fixed.
    #[arg(long, required_unless_present = "gate", conflicts_with = "gate")]
    spec: Option<PathBuf>,
    /// The exam's seed. Choose one the training data never drew from. The
    /// gate derives it from the checkpoint.
    #[arg(long, required_unless_present = "gate", conflicts_with = "gate")]
    seed: Option<u64>,
    /// Run the chat's acceptance gate: the fixed exam, the seed of the
    /// checkpoint's SHA-256, a backbone candidate, and failure when a
    /// criterion fails.
    #[arg(long)]
    gate: bool,
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Also write every judged turn as JSON lines here, for failure
    /// analysis: the frame, the reply and its judgement.
    #[arg(long)]
    replies: Option<PathBuf>,
}

/// The exam of one candidate and where its judged turns go.
struct Probe<'a> {
    exam: &'a AcceptanceExam,
    spec: &'a AcceptanceSpec,
    bpe: &'a Bpe,
    ctx: usize,
    replies: Option<BufWriter<fs::File>>,
}

impl Probe<'_> {
    fn run(mut self, scorer: &mut impl WindowScorer) -> io::Result<AcceptanceMetrics> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let replies = &mut self.replies;
        let metrics = observe_acceptance(self.exam, self.spec, self.bpe, self.ctx, |prompts, max_new| scorer.greedy_until(prompts, max_new, END_OF_TURN, threads), |t| {
            replies.as_mut().map_or(Ok(()), |w| writeln!(w, "{}", turn_record(&t)))
        })?;
        if let Some(mut w) = self.replies {
            w.flush()?;
        }
        Ok(metrics)
    }
}

pub fn run(a: &ProbeArgs) -> io::Result<()> {
    let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_owned());
    let bytes = fs::read(&a.checkpoint)?;
    let (spec, seed) = match (a.gate, &a.spec, a.seed) {
        (true, _, _) => (GATE_SPEC, gate_seed(&bytes)),
        (false, Some(path), Some(seed)) => (serde_json::from_slice(&fs::read(path)?).map_err(io::Error::other)?, seed),
        _ => return Err(invalid("give a spec and a seed, or --gate")),
    };
    let checkpoint_sha256 = Digest::of(&bytes);
    let candidate = Candidate::load(&bytes)?;
    drop(bytes);
    let (family, tokenizer, ctx, step) = match &candidate {
        Candidate::Transformer(c) => ("transformer", c.config.tokenizer, c.layout.config.ctx, c.step),
        Candidate::Backbone(b) => ("backbone", b.config.tokenizer, b.config.backbone.ctx, b.state.step),
    };
    if a.gate && family != "backbone" {
        return Err(invalid("the acceptance gate judges NOE's backbone (ADR-044)"));
    }
    let identity = tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let exam = draw_acceptance(seed, &spec)?;
    let replies = a.replies.as_ref().map(fs::File::create).transpose()?.map(BufWriter::new);
    let probe = Probe { exam: &exam, spec: &spec, bpe: &bpe, ctx, replies };
    let metrics = match candidate {
        Candidate::Transformer(c) => probe.run(&mut InferEngine::new(&c.layout, &c.params, a.device, EVALUATION_SHARE).map_err(io::Error::from)?)?,
        Candidate::Backbone(b) => probe.run(&mut BackboneInference::new(a.device, &b.layout, &b.state.params, BACKBONE_DEVICE_SEQUENCES)?)?,
    };
    let failures = acceptance_failures(&metrics);
    let report = json!({"format": "noetaryn.acceptance-probe", "format_version": 2, "gate": a.gate, "family": family,
        "checkpoint_sha256": checkpoint_sha256, "checkpoint_step": step, "seed": seed, "spec": spec, "metrics": metrics,
        "accepted": failures.is_empty(), "failed": failures});
    println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
    verdict(a.gate, &failures)
}

/// The command's outcome: under the gate, an error naming every failed
/// criterion; a measurement decides nothing.
fn verdict(gate: bool, failures: &[&str]) -> io::Result<()> {
    if gate && !failures.is_empty() {
        return Err(io::Error::other(format!("the candidate fails the acceptance gate: {}", failures.join(", "))));
    }
    Ok(())
}

/// A judged turn as one JSON line.
fn turn_record(t: &JudgedTurn<'_>) -> serde_json::Value {
    json!({"session": t.session, "event": t.turn.event, "frame": t.turn.text, "context": t.turn.context,
        "retrieved": t.turn.retrieved.iter().map(|s| s.text()).collect::<Vec<_>>(), "reply": t.reply, "right": t.right, "false_claim": t.false_claim})
}

#[cfg(test)]
mod tests;
