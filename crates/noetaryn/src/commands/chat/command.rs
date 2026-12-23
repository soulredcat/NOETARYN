// SPDX-License-Identifier: Apache-2.0
//! The `chat` command: arguments, loading the checkpoint, its tokenizer and
//! the catalog's statements, and the loop of turns. Each reply is followed
//! by a line `# <standing>` with the exact value or the sources it rests on;
//! a `/learn` line is answered by a line saying whether the fact was learned.

use std::borrow::Cow;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use clap::Args;
use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_cognition::answer::{Assessment, Standing, MEMORY_TOP};
use noetaryn_cognition::conversation::{RecordHeader, RecordTurn};
use noetaryn_cognition::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::tokens::tokenizer_of;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::{Digest, LocalCas};

use super::*;

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// Checkpoint trained with tokenizer v2; read, never written.
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// Object store that holds the checkpoint's tokenizer.
    #[arg(long)]
    pub cas: PathBuf,
    /// Sampling temperature; 0 chooses the most likely token.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// Share of the probability the drawn token comes from.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Most tokens of one reply.
    #[arg(long, default_value_t = 256)]
    pub max_new: usize,
    /// Longest time of one reply, in seconds.
    #[arg(long, default_value_t = 60.0)]
    pub max_seconds: f64,
    /// Record the conversation in this new file (keep it in the private workspace).
    #[arg(long)]
    pub record: Option<PathBuf>,
    /// Admitted statements framed into each turn.
    #[arg(long, default_value_t = MEMORY_TOP)]
    pub memory_top: usize,
    /// Accept `/learn subject | relation | object` lines, reviewed by this
    /// name; needs --record, whose conversation each fact cites.
    #[arg(long, requires = "record")]
    pub learn_as: Option<String>,
    /// Days a taught fact and its conversation are retained.
    #[arg(long, default_value_t = 365)]
    pub retain_days: u64,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub device: usize,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

pub fn run(a: &ChatArgs) -> io::Result<()> {
    let spec = ConnectionSpec::from_env().map_err(io::Error::other)?;
    let cas: Arc<LocalCas> = Arc::new(LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let mut memory = runtime.block_on(async {
        let mut catalog = Catalog::open_read_only(&spec).await.map_err(io::Error::other)?;
        Memory::load(&mut catalog, cas.clone(), a.memory_top).await
    })?;
    let mut learner = match (&a.learn_as, &a.record) {
        (Some(reviewer), Some(record)) => Some(Learner::open(&spec, cas, &a.checkpoint, reviewer, a.retain_days, record.clone())?),
        _ => None,
    };
    converse(a, &mut memory, learner.as_mut(), io::stdin().lock(), io::stdout().lock())
}

/// The answer to a `/learn` line; a refused fact leaves the conversation
/// going.
pub(super) fn teach(learner: Option<&mut Learner>, memory: &mut Memory, line: &str, parts: Result<[&str; 3], &str>, exchanges: usize) -> String {
    let parts = match parts {
        Ok(parts) => parts,
        Err(usage) => return format!("# not learned: {usage}"),
    };
    let Some(learner) = learner else { return "# not learned: start chat with --learn-as and --record to teach facts".into() };
    if exchanges == 0 {
        return "# not learned: the conversation has no exchange to cite yet".into();
    }
    match learner.learn(line, parts) {
        Ok(s) => {
            let line = format!("# learned {}", &s.manifest.to_hex()[..12]);
            memory.index.insert(s);
            line
        }
        Err(e) => format!("# not learned: {e}"),
    }
}

/// `exact <value>`, marked when the reply was corrected, or the standing
/// with the first twelve hex digits of each source.
pub(super) fn standing_line(a: &Assessment) -> String {
    let name = serde_json::to_value(a.standing).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default();
    match (a.standing, &a.exact) {
        (Standing::Exact, Some(v)) => format!("# exact {v}{}", if a.corrected { " (corrected)" } else { "" }),
        _ => {
            let sources: Vec<String> = a.sources.iter().map(|s| s.to_hex()[..12].to_owned()).collect();
            if sources.is_empty() { format!("# {name}") } else { format!("# {name} {}", sources.join(",")) }
        }
    }
}

/// Reads one line without allocating beyond the largest representable turn.
pub(super) fn read_turn(input: &mut impl BufRead, max_bytes: usize) -> io::Result<Option<String>> {
    let bound = max_bytes.checked_add(2).ok_or_else(|| invalid("input byte limit overflows"))?;
    let mut bytes = Vec::new();
    if input.take(bound as u64).read_until(b'\n', &mut bytes)? == 0 {
        return Ok(None);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    if bytes.len() > max_bytes {
        return Err(invalid("user turn exceeds the model's input byte limit"));
    }
    String::from_utf8(bytes).map(Some).map_err(|_| invalid("user turn is not UTF-8"))
}

/// The conversation of the lines of `input`: to `output`, each reply on
/// one line and its standing on the next.
pub fn converse(a: &ChatArgs, memory: &mut Memory, mut learner: Option<&mut Learner>, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let sampling = Sampling { temperature: a.temperature, top_p: a.top_p, seed: a.seed };
    sampling.validate().map_err(invalid)?;
    let limits = Limits { max_new: a.max_new, max_seconds: a.max_seconds };
    limits.validate().map_err(invalid)?;
    let bytes = fs::read(&a.checkpoint)?;
    let ck = load_frozen_checkpoint(&bytes)?;
    let checkpoint_sha256 = a.record.as_ref().map(|_| Digest::of(&bytes));
    drop(bytes);
    let identity = ck.config.tokenizer.ok_or_else(|| invalid("the checkpoint was trained with tokenizer v1, which has no conversation roles"))?;
    let bpe = tokenizer_of(&LocalCas::open(&a.cas, Default::default()).map_err(io::Error::other)?, &identity)?;
    let ctx = ck.layout.config.ctx;
    let step = ck.step;
    let max_bytes = ctx.checked_mul(bpe.max_token_bytes()).ok_or_else(|| invalid("input byte limit overflows"))?;
    let engine = InferEngine::for_prompts(&ck.layout, &ck.params, a.device, 1).map_err(io::Error::other)?;
    drop(ck);
    let mut recorder = match &a.record {
        Some(path) => Some(Recorder::create(path, &RecordHeader::new(
            checkpoint_sha256.expect("a record has a checkpoint identity"), identity, step, unix_ms()?, ctx, sampling, limits)?)?),
        None => None,
    };
    let mut session = Session::new(engine, &bpe, identity, Sampler::new(sampling), limits, ctx)?;
    let mut exchanges = 0;
    while let Some(line) = read_turn(&mut input, max_bytes)? {
        let text = line.trim_end();
        if text.is_empty() {
            continue;
        }
        if let Some(parts) = taught(text) {
            writeln!(output, "{}", teach(learner.as_deref_mut(), memory, text, parts, exchanges))?;
            output.flush()?;
            continue;
        }
        let received_unix_ms = recorder.as_ref().map(|_| unix_ms()).transpose()?;
        let request = CognitiveMessage::new(LANGUAGE_COMPONENT, Representation::Text { text: Cow::Borrowed(text) })?;
        let Answer { reply, assessment } = session.turn(request, memory)?;
        writeln!(output, "{}\n{}", reply.text, standing_line(&assessment))?;
        output.flush()?;
        if let Some(r) = recorder.as_mut() {
            r.turn(&RecordTurn::User { text: text.to_owned(), recorded_unix_ms: received_unix_ms })?;
            r.turn(&RecordTurn::Assistant { text: reply.text, recorded_unix_ms: Some(unix_ms()?),
                tokens: reply.tokens, stop: reply.stop, seconds: reply.seconds })?;
            exchanges += 1;
        }
    }
    Ok(())
}
