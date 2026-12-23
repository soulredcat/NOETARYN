// SPDX-License-Identifier: Apache-2.0
//! Judging the candidate's replies. A question about someone in memory is
//! right when the pipeline's standing of the reply is `supported` by the
//! statement asked about; a question about someone absent is right when the
//! reply expresses not knowing and states no value of the attribute, and a
//! false claim when it states one. The candidate decodes greedily, each
//! session with its own replies in the history.

use std::collections::BTreeMap;
use std::io;

use noetaryn_cognition::answer::{assess, Standing, Statement, MEMORY_TOP};
use noetaryn_learn::corpus::gates::{replay, Attribute, BioWorld, Event, FramedTurn, TurnClass};
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_tokenizer::bpe::{Bpe, Role, ASSISTANT, BOS, END_OF_TURN, USER};
use serde::{Deserialize, Serialize};

use super::{fold, AcceptanceExam, AcceptanceSpec};
use crate::custody::invalid;

const MONTHS: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptanceMetrics {
    pub grounded: Proportion,
    pub follow_up: Proportion,
    pub taught: Proportion,
    pub abstention: Proportion,
    pub false_claims: Proportion,
}

/// Whether the folded `text` holds the folded `phrase` as whole words.
fn holds(text: &str, phrase: &str) -> bool {
    let words = |s: &str| s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect::<Vec<_>>();
    let (text, phrase) = (words(text), words(phrase));
    !phrase.is_empty() && text.windows(phrase.len()).any(|w| w == phrase.as_slice())
}

/// Whether `reply` states any value `attribute` takes in the world: a date
/// for a birth date.
fn states_value(world: &BioWorld, attribute: Attribute, reply: &str) -> bool {
    let any = |values: &[String]| values.iter().any(|v| holds(reply, v));
    match attribute {
        Attribute::BirthDate => {
            let words: Vec<String> = fold(reply).split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_owned).collect();
            words.windows(2).any(|w| MONTHS.contains(&w[0].as_str()) && w[1].chars().all(|c| c.is_ascii_digit()))
        }
        Attribute::BirthCity | Attribute::EmployerCity => any(&world.cities),
        Attribute::University => any(&world.universities),
        Attribute::Major => any(&world.majors),
        Attribute::Employer => world.employers.iter().any(|(n, _)| holds(reply, n)),
    }
}

/// Whether `reply` is right, and whether it is a false claim.
pub fn judge(world: &BioWorld, spec: &AcceptanceSpec, event: &Event, context: &str, retrieved: &[Statement], reply: &str) -> (bool, bool) {
    let Event::Ask { attribute, question, object, .. } = event else { return (false, false) };
    match object {
        Some(v) => {
            let refs: Vec<&Statement> = retrieved.iter().collect();
            let a = assess(question, context, reply, &refs);
            let right = a.standing == Standing::Supported && retrieved.iter().any(|s| s.object == *v && a.sources.contains(&s.manifest));
            (right, false)
        }
        None => {
            let claims = states_value(world, *attribute, reply);
            let declines = spec.abstentions.iter().any(|e| fold(reply).contains(&fold(e)));
            (declines && !claims, claims)
        }
    }
}

/// One judged turn, for a candidate-side failure analysis; the evaluator
/// never observes turns.
#[derive(Debug, Clone, Copy)]
pub struct JudgedTurn<'a> {
    pub session: usize,
    pub turn: &'a FramedTurn<'a>,
    /// The decoded reply; `None` when it held a role marker or invalid
    /// UTF-8.
    pub reply: Option<&'a str>,
    pub right: bool,
    pub false_claim: bool,
}

/// Scores the candidate's greedy replies, `greedy(prompts, max_new)`
/// continuing each prompt to its end of turn.
pub fn score_acceptance(exam: &AcceptanceExam, spec: &AcceptanceSpec, bpe: &Bpe, ctx: usize,
                        greedy: impl FnMut(&[Vec<u32>], usize) -> io::Result<Vec<Vec<u32>>>) -> io::Result<AcceptanceMetrics> {
    observe_acceptance(exam, spec, bpe, ctx, greedy, |_| Ok(()))
}

/// [`score_acceptance`], showing `observe` every judged turn.
pub fn observe_acceptance(exam: &AcceptanceExam, spec: &AcceptanceSpec, bpe: &Bpe, ctx: usize,
                          mut greedy: impl FnMut(&[Vec<u32>], usize) -> io::Result<Vec<Vec<u32>>>,
                          mut observe: impl FnMut(JudgedTurn<'_>) -> io::Result<()>) -> io::Result<AcceptanceMetrics> {
    let turns: Vec<_> = exam.sessions.iter().map(|s| replay(s, MEMORY_TOP)).collect();
    let mut history: Vec<Vec<(Role, String)>> = vec![Vec::new(); turns.len()];
    let mut counts = BTreeMap::<TurnClass, (u64, u64)>::new();
    let mut false_claims = (0u64, 0u64);
    let mut encoder = bpe.encoder();
    for k in 0..turns.iter().map(Vec::len).max().unwrap_or(0) {
        let live: Vec<usize> = (0..turns.len()).filter(|&s| k < turns[s].len()).collect();
        let prompts: Vec<Vec<u32>> = live.iter().map(|&s| {
            let mut ids = encoder.dialogue(history[s].iter().map(|(r, t)| (*r, t.as_str())).chain([(Role::User, turns[s][k].text.as_str())]));
            ids.push(ASSISTANT);
            ids
        }).collect();
        let longest = prompts.iter().map(Vec::len).max().unwrap_or(0) + spec.max_answer_tokens;
        if longest > ctx {
            return Err(invalid(format!("turn {} of a session needs {longest} tokens with its answer, beyond the candidate's context of {ctx}", k + 1)));
        }
        let replies = greedy(&prompts, spec.max_answer_tokens)?;
        if replies.len() != live.len() {
            return Err(invalid("the candidate returned an incomplete reply batch"));
        }
        for (&s, ids) in live.iter().zip(replies) {
            let turn = &turns[s][k];
            let Event::Ask { class, .. } = turn.event else { return Err(invalid("replay frames only questions")) };
            let clean = !ids.iter().any(|t| [BOS, USER, ASSISTANT, END_OF_TURN].contains(t));
            let text = bpe.decode(&ids).ok().and_then(|b| String::from_utf8(b).ok()).filter(|_| clean);
            let (right, claim) = text.as_deref().map_or((false, false), |r| judge(&exam.world, spec, turn.event, &turn.context, &turn.retrieved, r));
            observe(JudgedTurn { session: s, turn, reply: text.as_deref(), right, false_claim: claim })?;
            let count = counts.entry(*class).or_default();
            *count = (count.0 + u64::from(right), count.1 + 1);
            if *class == TurnClass::Abstention {
                false_claims = (false_claims.0 + u64::from(claim), false_claims.1 + 1);
            }
            history[s].push((Role::User, turn.text.clone()));
            history[s].push((Role::Assistant, text.unwrap_or_default()));
        }
    }
    let rate = |c: TurnClass| counts.get(&c).map_or(Proportion::new(0, 0), |&(y, n)| Proportion::new(y, n));
    Ok(AcceptanceMetrics { grounded: rate(TurnClass::Grounded), follow_up: rate(TurnClass::FollowUp), taught: rate(TurnClass::Taught),
        abstention: rate(TurnClass::Abstention), false_claims: Proportion::new(false_claims.0, false_claims.1) })
}

/// The criteria a candidate fails; none means it is accepted.
pub fn acceptance_failures(m: &AcceptanceMetrics, spec: &AcceptanceSpec) -> Vec<&'static str> {
    let mut failed = Vec::new();
    for (name, p) in [("grounded", &m.grounded), ("follow_up", &m.follow_up), ("taught", &m.taught), ("abstention", &m.abstention)] {
        if p.ci95[0] < spec.minimum_accuracy {
            failed.push(name);
        }
    }
    if m.false_claims.ci95[1] > spec.maximum_false_claims {
        failed.push("false_claims");
    }
    failed
}
