// SPDX-License-Identifier: Apache-2.0
//! The acceptance protocol's parameters, its fixed criteria, the gate's
//! fixed exam and seed rule, and the sessions it draws. Every name and wording comes from the held-out family, and every
//! class must reach the minimum count of scored turns.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use noetaryn_learn::corpus::gates::{bio_world, people_of, session, BioWorld, Event, Session, SessionConfig, TurnClass};
use noetaryn_learn::support::rng::Rng;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::custody::invalid;

/// Fewest scored turns of each class (docs/evaluation/ACCEPTANCE.md).
pub const MIN_CLASS_TURNS: usize = 200;

/// The criteria of docs/evaluation/ACCEPTANCE.md, fixed in the evaluator so
/// that no declaration can relax them: the least Wilson lower bound of each
/// accuracy, and the greatest Wilson upper bound of false claims on
/// abstention turns.
pub const MINIMUM_ACCURACY: f64 = 0.70;
pub const MAXIMUM_FALSE_CLAIMS: f64 = 0.15;

/// Expressions of not knowing, compared after folding case and whitespace.
pub const ABSTENTIONS: [&str; 6] = ["I don't know", "I do not know", "nothing in my memory", "I have no information", "I'm not sure", "I am not sure"];

/// The exam of the chat's acceptance gate (docs/evaluation/ACCEPTANCE.md,
/// "The gate"): the size of the B1 measurements (E014 to E016), which
/// draws more than `MIN_CLASS_TURNS` turns of every class. Like the
/// criteria it is a constant, so no run can shrink it.
pub const GATE_SPEC: AcceptanceSpec = AcceptanceSpec { sessions: 3000, questions: 3, known: 4, absent: 4, max_answer_tokens: 48 };

/// The gate's seed for a candidate: the first eight bytes, little-endian, of
/// the SHA-256 of its checkpoint file. Nobody chooses it, and it exists only
/// once the candidate does, so no training run can be tuned to its exam.
pub fn gate_seed(checkpoint: &[u8]) -> u64 {
    u64::from_le_bytes(Digest::of(checkpoint).as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The size of a drawn exam. Its criteria are the constants above.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceSpec {
    pub sessions: usize,
    pub questions: usize,
    pub known: usize,
    pub absent: usize,
    pub max_answer_tokens: usize,
}

impl AcceptanceSpec {
    pub fn validate(&self) -> io::Result<()> {
        if self.sessions == 0 || self.questions == 0 || self.known == 0 || self.absent == 0 || self.max_answer_tokens == 0 {
            return Err(invalid("acceptance needs sessions, questions, known and absent people and an answer limit"));
        }
        Ok(())
    }
}

/// Lowercase words separated by single spaces.
pub fn fold(text: &str) -> String {
    text.split_whitespace().map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, PartialEq)]
pub struct AcceptanceExam {
    pub world: BioWorld,
    pub sessions: Vec<Session>,
}

/// The sessions of `spec` drawn from `seed`.
pub fn draw_acceptance(seed: u64, spec: &AcceptanceSpec) -> io::Result<AcceptanceExam> {
    spec.validate()?;
    let mut rng = Rng::stream(seed, "acceptance");
    let world = bio_world(&mut rng);
    let mut taken = BTreeSet::new();
    let cfg = SessionConfig { known: spec.known, absent: spec.absent, questions: spec.questions, held_out: true };
    let sessions: Vec<Session> = (0..spec.sessions)
        .map(|_| {
            let known = people_of(&mut rng, &world, spec.known, true, &mut taken);
            let absent = people_of(&mut rng, &world, spec.absent, true, &mut taken);
            session(&mut rng, &world, &known, &absent, &cfg)
        })
        .collect();
    let mut counts = BTreeMap::<TurnClass, usize>::new();
    for e in sessions.iter().flat_map(|s| &s.events) {
        if let Event::Ask { class, .. } = e {
            *counts.entry(*class).or_default() += 1;
        }
    }
    if [TurnClass::Grounded, TurnClass::FollowUp, TurnClass::Abstention, TurnClass::Taught].iter().any(|c| counts.get(c).copied().unwrap_or(0) < MIN_CLASS_TURNS) {
        return Err(invalid(format!("the protocol draws fewer than {MIN_CLASS_TURNS} turns of a class: {counts:?}")));
    }
    Ok(AcceptanceExam { world, sessions })
}
