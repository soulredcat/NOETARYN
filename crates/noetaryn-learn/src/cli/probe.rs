// SPDX-License-Identifier: Apache-2.0
//! `probe-chains`: how far a checkpoint's chain lookup reaches, for either
//! architecture family. It decodes
//! chains of 1 to 10 hops, and chains of 3 hops among more distractors,
//! and records where each answer first leaves the lookup path. It is a
//! development diagnostic on fresh seeded items, not an evaluation: the
//! independent evaluator decides experiments.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use clap::ValueEnum;
use noetaryn_learn::compute::cpu::parallel::par_each;
use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::corpus::synth::{chain_queries, chain_trace, chain_with, Example};
use noetaryn_learn::corpus::tokenizer::{decode, encode_document};
use noetaryn_learn::evaluation::candidate::{Candidate, BACKBONE_DEVICE_SEQUENCES};
use noetaryn_learn::evaluation::scoring::Scorer;
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::support::rng::Rng;
use noetaryn_store::Digest;
use serde_json::{json, Value};

/// How the checkpoint was trained to write chain answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(super) enum ChainAnswer {
    /// The value alone.
    Value,
    /// The lookup trace `c,a,7`.
    Trace,
    /// Restated queries `c;?c:a;?a:7`.
    Queries,
}

/// (hops, distractor chain lengths): hop counts 1-10 with the generator's
/// one distractor chain of two statements; three hops among more and
/// longer distractor chains; long chains with no distractor.
const CONDITIONS: &[(usize, &[usize])] = &[
    (1, &[2]),
    (2, &[2]),
    (3, &[2]),
    (4, &[2]),
    (5, &[2]),
    (6, &[2]),
    (7, &[2]),
    (8, &[2]),
    (9, &[2]),
    (10, &[2]),
    (3, &[2, 2]),
    (3, &[2, 2, 2]),
    (3, &[2, 2, 2, 2]),
    (3, &[4]),
    (3, &[6]),
    (5, &[]),
    (6, &[]),
    (8, &[]),
];

const BLOCK: usize = 1024;

pub(super) fn run(
    checkpoint: &Path,
    answer: ChainAnswer,
    items: usize,
    seed: u64,
    device: usize,
    out: &Path,
) -> io::Result<()> {
    if out.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "choose a new probe output file",
        ));
    }
    let bytes = fs::read(checkpoint)?;
    let candidate = Candidate::load(&bytes)?;
    candidate.require_tokenizer_v1()?;
    let digest = Digest::of(&bytes).to_hex();
    drop(bytes);
    let (ctx, threads) = (candidate.ctx(), super::threads_or_default(None));
    let conditions = match &candidate {
        Candidate::Transformer(ck) => {
            let mut engine = InferEngine::for_prompts(&ck.layout, &ck.params, device, items.min(BLOCK))?;
            measure(&mut engine, answer, items, seed, ctx, threads)?
        }
        // Under the exit rule, with the evaluator's fixed batch.
        Candidate::Backbone(b) => {
            let mut engine = BackboneInference::new(device, &b.layout, &b.state.params, BACKBONE_DEVICE_SEQUENCES)?;
            measure(&mut engine, answer, items, seed, ctx, threads)?
        }
    };
    let report = json!({
        "format": "noetaryn.chain-probe",
        "format_version": 1,
        "checkpoint_sha256": digest,
        "answer": format!("{answer:?}").to_lowercase(),
        "items_per_condition": items,
        "seed": seed,
        "failure_kinds": "First divergence at zero-based path index: short, early_true or early_false (premature digit), wrong_value, skip, repeat, distractor, other, malformed (query syntax or key), long (extra output after a correct path)",
        "conditions": conditions,
    });
    let dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.as_file().sync_all()?;
    file.persist_noclobber(out)?;
    fs::File::open(dir)?.sync_all()
}

struct Condition {
    label: String,
    rng: Rng,
    longest: usize,
    correct: u64,
    failures: BTreeMap<String, u64>,
}

pub(super) fn measure(
    scorer: &mut impl Scorer,
    answer: ChainAnswer,
    items: usize,
    seed: u64,
    ctx: usize,
    threads: usize,
) -> io::Result<Vec<Value>> {
    let mut states = Vec::new();
    for &(hops, distractors) in CONDITIONS {
        let lengths = distractors.iter().map(usize::to_string).collect::<Vec<_>>().join("+");
        let label = format!("hops{hops}-distractors{lengths}");
        let rng = Rng::stream(seed, &format!("chain-probe/{label}"));
        states.push(Condition {
            label,
            rng,
            longest: 0,
            correct: 0,
            failures: BTreeMap::new(),
        });
    }

    // Each condition owns its stream across blocks. Thread count and
    // memory limits cannot change either the examples or their ordering.
    for start in (0..items).step_by(BLOCK) {
        let count = BLOCK.min(items - start);
        let batches = par_each(states, threads, |i, mut state| {
            let (hops, distractors) = CONDITIONS[i];
            let mut examples = Vec::with_capacity(count);
            let mut prompts = Vec::with_capacity(count);
            for _ in 0..count {
                let mut e = chain_with(&mut state.rng, hops, distractors).expect("condition fits alphabet");
                state.longest = state.longest.max(e.prompt.len());
                e.answer = match answer {
                    ChainAnswer::Value => e.answer,
                    ChainAnswer::Trace => chain_trace(&e.prompt).expect("valid chain"),
                    ChainAnswer::Queries => chain_queries(&e.prompt).expect("valid chain"),
                };
                prompts.push(encode_document(&e.prompt));
                examples.push(e);
            }
            (state, examples, prompts)
        });
        states = Vec::with_capacity(CONDITIONS.len());
        for (mut state, examples, prompts) in batches {
            // Fixed-length answers per condition. Require context even for
            // the last prediction (BOS), so truncation cannot score a hit.
            let max_new = examples[0].answer.len() + 1;
            if state.longest + max_new > ctx {
                return Err(super::invalid(format!("{} exceeds context {ctx}", state.label)));
            }
            let outputs = scorer.greedy(&prompts, max_new, threads)?;
            if outputs.len() != count {
                return Err(super::invalid("incomplete probe batch"));
            }
            for (e, tokens) in examples.iter().zip(outputs) {
                let out = decode(&tokens);
                if out == e.answer {
                    state.correct += 1;
                } else {
                    *state.failures.entry(divergence(answer, e, &out)).or_default() += 1;
                }
            }
            states.push(state);
        }
    }
    Ok(states
        .into_iter()
        .zip(CONDITIONS)
        .map(|(s, (hops, distractors))| {
            json!({
                "label": s.label,
                "hops": hops,
                "distractor_chains": distractors,
                "longest_prompt_bytes": s.longest,
                "accuracy": Proportion::new(s.correct, items as u64),
                "failures": s.failures,
            })
        })
        .collect())
}

/// Compare one lookup at a time. A later broken query must never mask an
/// earlier wrong binding. Each symbol in the generator is a single byte.
pub(super) fn divergence(answer: ChainAnswer, e: &Example, out: &str) -> String {
    let step = match answer {
        ChainAnswer::Value => 1,
        ChainAnswer::Trace => 2,
        ChainAnswer::Queries => 5,
    };
    let want = e.answer.as_bytes();
    let got = out.as_bytes();
    for (k, index) in (0..want.len()).step_by(step).enumerate() {
        if index > 0 {
            let from = index - step + 1;
            let end = index.min(got.len());
            if got[from..end] != want[from..end] {
                return format!("malformed@{k}");
            }
        }
        let Some(&g) = got.get(index) else {
            return format!("short@{k}");
        };
        if g == want[index] {
            continue;
        }
        let kind = if g.is_ascii_digit() {
            if index + 1 == want.len() {
                "wrong_value"
            } else if Some(&g) == want.last() {
                "early_true"
            } else {
                "early_false"
            }
        } else if !g.is_ascii_lowercase() {
            "other"
        } else if want[index + 1..].contains(&g) {
            "skip"
        } else if want[..index].contains(&g) || e.prompt.as_bytes()[e.prompt.len() - 2] == g {
            "repeat"
        } else if e.prompt.as_bytes()[6..].windows(2).any(|pair| pair == [g, b'=']) {
            "distractor"
        } else {
            "other"
        };
        return format!("{kind}@{k}");
    }
    "long".into()
}
