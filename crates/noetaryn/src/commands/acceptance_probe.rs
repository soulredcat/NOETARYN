// SPDX-License-Identifier: Apache-2.0
//! The `acceptance-probe` command: the usability acceptance exam of
//! docs/evaluation/ACCEPTANCE.md drawn from a seed the researcher chooses,
//! decoded by a frozen checkpoint and judged by the evaluator's own
//! library. It is a candidate-side measurement: the independent evaluator
//! draws its exam from a seed only it holds and alone decides (M9).

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use noetaryn_eval::acceptance::{acceptance_failures, draw_acceptance, observe_acceptance, AcceptanceSpec, JudgedTurn};
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::LocalCas;
use noetaryn_tokenizer::bpe::END_OF_TURN;
use serde_json::json;

#[derive(Debug, clap::Args)]
pub struct ProbeArgs {
    /// Checkpoint trained with tokenizer v2; read, never written.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Object store that holds the checkpoint's tokenizer.
    #[arg(long)]
    cas: PathBuf,
    /// JSON AcceptanceSpec.
    #[arg(long)]
    spec: PathBuf,
    /// The exam's seed. Choose one the training data never drew from.
    #[arg(long)]
    seed: u64,
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Also write every judged turn as JSON lines here, for failure
    /// analysis: the frame, the reply and its judgement.
    #[arg(long)]
    replies: Option<PathBuf>,
}

pub fn run(a: &ProbeArgs) -> io::Result<()> {
    let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_owned());
    let spec: AcceptanceSpec = serde_json::from_slice(&fs::read(&a.spec)?).map_err(io::Error::other)?;
    let exam = draw_acceptance(a.seed, &spec)?;
    let ck = load_frozen_checkpoint(&fs::read(&a.checkpoint)?)?;
    let identity = ck.config.tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let (ctx, step) = (ck.layout.config.ctx, ck.step);
    let mut engine = InferEngine::new(&ck.layout, &ck.params, a.device, EVALUATION_SHARE).map_err(io::Error::from)?;
    drop(ck);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut replies = a.replies.as_ref().map(fs::File::create).transpose()?.map(BufWriter::new);
    let metrics = observe_acceptance(&exam, &spec, &bpe, ctx, |prompts, max_new| engine.greedy_until(prompts, max_new, END_OF_TURN, threads), |t| {
        replies.as_mut().map_or(Ok(()), |w| writeln!(w, "{}", turn_record(&t)))
    })?;
    if let Some(mut w) = replies {
        w.flush()?;
    }
    let failures = acceptance_failures(&metrics, &spec);
    let report = json!({"format": "noetaryn.acceptance-probe", "format_version": 1, "candidate_side": true,
        "checkpoint_step": step, "spec": spec, "metrics": metrics, "accepted": failures.is_empty(), "failed": failures});
    println!("{}", serde_json::to_string_pretty(&report).map_err(io::Error::other)?);
    Ok(())
}

/// A judged turn as one JSON line.
fn turn_record(t: &JudgedTurn<'_>) -> serde_json::Value {
    json!({"session": t.session, "event": t.turn.event, "frame": t.turn.text, "context": t.turn.context,
        "retrieved": t.turn.retrieved.iter().map(|s| s.text()).collect::<Vec<_>>(), "reply": t.reply, "right": t.right, "false_claim": t.false_claim})
}
