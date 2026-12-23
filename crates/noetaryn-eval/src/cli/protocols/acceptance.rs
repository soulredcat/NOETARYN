// SPDX-License-Identifier: Apache-2.0
//! The usability acceptance protocol (docs/evaluation/ACCEPTANCE.md):
//! declared from a binding on standard input, sealed by a seed drawn from
//! the operating system that only the evaluator holds, and scored once. The
//! binding names the candidate and the exam's size; the criteria are the
//! evaluator's constants, so a declaration cannot relax them (ADR-043).

use std::io;
use std::path::PathBuf;

use noetaryn_eval::acceptance::{acceptance_failures, draw_acceptance, score_acceptance, AcceptanceBinding};
use noetaryn_eval::custody::{invalid, write_new, State};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::END_OF_TURN;
use serde_json::json;

use crate::cli::memory::{private_input, stage_bytes, MAX_FROZEN_BINDING_BYTES};
use crate::cli::{common::*, log};

const BINDING: &str = "acceptance-binding.json";
const SEED: &str = "acceptance-seed.json";

struct Declared {
    dir: PathBuf,
    binding: AcceptanceBinding,
    digest: Digest,
}

fn check(binding: &AcceptanceBinding, name: &str) -> io::Result<()> {
    binding.validate()?;
    if binding.protocol.name != name || binding.protocol.evaluator_sha256.to_hex() != binary_sha256()? {
        return Err(invalid("the acceptance binding must name this protocol and evaluator binary"));
    }
    Ok(())
}

impl Declared {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = private_input(&dir, BINDING, MAX_FROZEN_BINDING_BYTES)?;
        let binding: AcceptanceBinding = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid stored acceptance binding"))?;
        check(&binding, name)?;
        Ok(Self { dir, binding, digest: Digest::of(&bytes) })
    }
}

pub(in crate::cli) fn declare_acceptance(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let bytes = read_stdin(MAX_FROZEN_BINDING_BYTES)?;
    check(&serde_json::from_slice(&bytes).map_err(|_| invalid("invalid acceptance binding"))?, name)?;
    stage_bytes(state, name, BINDING, &bytes)?;
    let d = Declared::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    if let Some((env, _)) = log::entries(&log_path)?.into_iter().find(|(_, s)| s["kind"] == "declare-acceptance") {
        return print_json(&env);
    }
    print_json(&log::record(state, &log_path, "declare-acceptance", ("protocol", json!({"name": name, "sha256": d.digest})),
        json!({"registered": d.binding.protocol}))?)
}

pub(in crate::cli) fn score_acceptance_protocol(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = Declared::open(state, name)?;
    let log_path = d.dir.join("log.jsonl");
    let entries = log::entries(&log_path)?;
    let declared = entries.iter().find(|(_, s)| s["kind"] == "declare-acceptance").ok_or_else(|| invalid("declare the acceptance protocol before scoring"))?;
    if declared.1["protocol"]["sha256"] != d.digest.to_hex() {
        return Err(invalid("acceptance declaration digest mismatch"));
    }
    if let Some((env, _)) = entries.iter().find(|(_, s)| s["kind"] == "score-acceptance") {
        return print_json(env);
    }
    let p = &d.binding.protocol;
    let bpe = d.binding.validate()?;
    let subject = json!({"name": name, "sha256": d.digest});
    let seed_path = d.dir.join(SEED);
    if !seed_path.exists() {
        let seed = getrandom::u64().map_err(|e| io::Error::other(format!("operating-system randomness: {e}")))?;
        write_new(&seed_path, seed.to_string().as_bytes())?;
    }
    let seed: u64 = String::from_utf8(private_input(&d.dir, SEED, 32)?).ok().and_then(|s| s.parse().ok()).ok_or_else(|| invalid("invalid acceptance seed"))?;
    let exam = draw_acceptance(seed, &p.spec)?;
    let exam_digest = Digest::of(&serde_json::to_vec(&exam.sessions).map_err(io::Error::other)?);
    match entries.iter().find(|(_, s)| s["kind"] == "seal-acceptance") {
        Some((_, sealed)) if sealed["exam"]["sha256"] != exam_digest.to_hex() => return Err(invalid("sealed acceptance exam digest mismatch")),
        Some(_) => {}
        None => {
            log::record(state, &log_path, "seal-acceptance", ("protocol", subject.clone()), json!({"exam": {"sha256": exam_digest, "sessions": exam.sessions.len()}}))?;
        }
    }
    let checkpoint = read_stdin(p.checkpoint_bytes)?;
    let loaded = p.frozen().load_checkpoint(&checkpoint, &bpe)?;
    drop(checkpoint);
    let mut positions = 0u64;
    let mut budget = |prompts: &[Vec<u32>], max_new: usize| -> io::Result<()> {
        positions += prompts.iter().map(|q| (q.len() + max_new) as u64).sum::<u64>();
        if positions > p.max_total_positions { Err(invalid("the acceptance exam exceeds its registered positions")) } else { Ok(()) }
    };
    let metrics = match p.scoring {
        Scoring::Cpu => {
            let mut s = ModelScorer { layout: &loaded.layout, params: &loaded.params };
            score_acceptance(&exam, &p.spec, &bpe, p.context_tokens, |q, n| { budget(q, n)?; s.greedy_until(q, n, END_OF_TURN, threads()) })
        }
        Scoring::Cuda => {
            let mut s = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
            score_acceptance(&exam, &p.spec, &bpe, p.context_tokens, |q, n| { budget(q, n)?; s.greedy_until(q, n, END_OF_TURN, threads()) })
        }
    }?;
    let failed = acceptance_failures(&metrics);
    print_json(&log::record(state, &log_path, "score-acceptance", ("protocol", subject),
        json!({"exam": {"sha256": exam_digest}, "candidate": {"sha256": p.checkpoint_sha256, "bytes": p.checkpoint_bytes,
            "parameters": loaded.layout.total, "checkpoint_step": loaded.step, "tokenizer": p.tokenizer},
            "scoring": p.scoring, "metrics": metrics, "accepted": failed.is_empty(), "failed": failed}))?)
}
