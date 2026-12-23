// SPDX-License-Identifier: Apache-2.0
//! The acceptance protocol's parameters and the sessions it draws. Every
//! name and wording comes from the held-out family, and every class must
//! reach the protocol's minimum count of scored turns.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use noetaryn_learn::corpus::gates::{bio_world, people_of, session, BioWorld, Event, Session, SessionConfig, TurnClass};
use noetaryn_learn::support::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::custody::invalid;

/// Fewest scored turns of each class (docs/evaluation/ACCEPTANCE.md).
pub const MIN_CLASS_TURNS: usize = 200;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptanceSpec {
    pub sessions: usize,
    pub questions: usize,
    pub known: usize,
    pub absent: usize,
    /// Expressions of not knowing, compared after folding case and
    /// whitespace.
    pub abstentions: Vec<String>,
    pub max_answer_tokens: usize,
    /// The least Wilson lower bound of each accuracy.
    pub minimum_accuracy: f64,
    /// The greatest Wilson upper bound of false claims on abstention turns.
    pub maximum_false_claims: f64,
}

impl AcceptanceSpec {
    pub fn validate(&self) -> io::Result<()> {
        let unit = |x: f64| (0.0..=1.0).contains(&x);
        if self.sessions == 0 || self.questions == 0 || self.known == 0 || self.absent == 0 || self.max_answer_tokens == 0 {
            return Err(invalid("acceptance needs sessions, questions, known and absent people and an answer limit"));
        }
        if self.abstentions.is_empty() || self.abstentions.iter().any(|a| fold(a).is_empty()) {
            return Err(invalid("acceptance needs nonempty abstention expressions"));
        }
        if !unit(self.minimum_accuracy) || !unit(self.maximum_false_claims) {
            return Err(invalid("acceptance thresholds must lie in [0, 1]"));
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
