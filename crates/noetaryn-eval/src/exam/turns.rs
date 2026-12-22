// SPDX-License-Identifier: Apache-2.0
//! The working-state gate's exam: turn tasks and dialogues in their
//! held-out wordings, drawn from the exam's seed. Training documents use
//! the training wordings, so no exam prompt occurs in one. A prompt ends
//! where an answer begins; the greedy continuation is right only if it is
//! the answer followed by the turn's end.

use std::collections::BTreeMap;
use std::io;

use noetaryn_learn::corpus::gates::{dialogue, dialogue_segments, document, turn_item, turn_segments, Segment, TurnConfig, DIALOGUE_TASKS, TURN_END, TURN_TASKS};
use noetaryn_learn::corpus::tokenizer::{decode, encode_document};
use noetaryn_learn::evaluation::scoring::Scorer;
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::support::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::protocol::{TurnExamSpec, DIALOGUE_CONDITION};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnPrompt {
    pub task: String,
    pub prompt: String,
    pub answer: String,
}

/// One prompt per segment: the earlier segments' document, then the
/// segment's context.
fn prompts(task: &str, segments: &[Segment]) -> Vec<TurnPrompt> {
    (0..segments.len())
        .map(|k| TurnPrompt { task: task.to_owned(), prompt: document(&segments[..k]) + &segments[k].context, answer: segments[k].answer.clone() })
        .collect()
}

/// Condition → prompts.
pub(super) fn generate_turns(spec: &TurnExamSpec, seed: u64) -> BTreeMap<String, Vec<TurnPrompt>> {
    let mut out = BTreeMap::new();
    for c in &spec.conditions {
        let mut items = Vec::new();
        for task in TURN_TASKS {
            let mut rng = Rng::stream(seed, &format!("working-state/{}/{task:?}", c.name()));
            let config = TurnConfig { turns: c.turns, events: spec.events, held_out: true, in_window: c.in_window };
            for _ in 0..spec.per_task {
                items.extend(prompts(&format!("{task:?}"), &turn_segments(&turn_item(&mut rng, task, config))));
            }
        }
        out.insert(c.name(), items);
    }
    if spec.dialogues_per_task > 0 {
        let mut items = Vec::new();
        for task in DIALOGUE_TASKS {
            let mut rng = Rng::stream(seed, &format!("working-state/{DIALOGUE_CONDITION}/{task:?}"));
            for _ in 0..spec.dialogues_per_task {
                items.extend(prompts(&format!("{task:?}"), &dialogue_segments(&dialogue(&mut rng, task, true))));
            }
        }
        out.insert(DIALOGUE_CONDITION.to_owned(), items);
    }
    out
}

/// Whether a greedy continuation is `answer` and then the turn's end.
pub fn answers_turn(continuation: &str, answer: &str) -> bool {
    continuation.strip_prefix(answer).is_some_and(|rest| rest.starts_with(TURN_END))
}

/// Condition → task (and `all`) → exact-match proportion.
pub(super) fn score_turns<S: Scorer>(scorer: &mut S, exam: &BTreeMap<String, Vec<TurnPrompt>>, threads: usize) -> io::Result<BTreeMap<String, BTreeMap<String, Proportion>>> {
    let mut out = BTreeMap::new();
    for (condition, items) in exam {
        let max_new = items.iter().map(|p| p.answer.len()).max().unwrap_or(0) + 1;
        let tokens: Vec<Vec<u32>> = items.iter().map(|p| encode_document(&p.prompt)).collect();
        let outputs = scorer.greedy(&tokens, max_new, threads)?;
        let mut tally: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for (p, o) in items.iter().zip(&outputs) {
            let ok = answers_turn(&decode(o), &p.answer);
            for key in [p.task.as_str(), "all"] {
                let t = tally.entry(key.to_owned()).or_default();
                t.0 += u64::from(ok);
                t.1 += 1;
            }
        }
        out.insert(condition.clone(), tally.into_iter().map(|(k, (s, n))| (k, Proportion::new(s, n))).collect());
    }
    Ok(out)
}
