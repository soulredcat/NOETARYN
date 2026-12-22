// SPDX-License-Identifier: Apache-2.0
//! Propositional entailment: premises entail a conclusion exactly when the
//! premises and the negated conclusion have no model. The search answers
//! with a countermodel or a refutation, and `certifies` checks either from
//! the formulas alone: it evaluates a countermodel directly and replays a
//! refutation against the deterministic encoding.

use super::dpll::{solve, Search};
use super::formula::{encode, Cnf, Formula};
use super::proof::Refutation;
use serde::{Deserialize, Serialize};

/// The verdict on an entailment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Entailment {
    /// The premises entail the conclusion: a refutation of the premises and
    /// the negated conclusion.
    Entailed(Refutation),
    /// An assignment of the user variables that makes every premise true and
    /// the conclusion false.
    Countermodel(Vec<bool>),
    /// The search budget ran out, or the encoding is too large.
    Unknown,
}

/// Decides whether `premises` entail `conclusion`, visiting at most
/// `budget` search nodes.
pub fn entails(premises: &[Formula], conclusion: &Formula, budget: u64) -> Entailment {
    let Some(cnf) = encoding(premises, conclusion) else {
        return Entailment::Unknown;
    };
    match solve(&cnf, budget) {
        Search::Refuted(refutation) => Entailment::Entailed(refutation),
        Search::Model(model) => {
            let users = users(premises, conclusion) as usize;
            Entailment::Countermodel(model[1..=users].to_vec())
        }
        Search::Exhausted => Entailment::Unknown,
    }
}

/// True if `verdict` is a certificate for this entailment: a countermodel
/// makes every premise true and the conclusion false, and a refutation
/// derives the empty clause from the encoding. `Unknown` certifies nothing.
pub fn certifies(premises: &[Formula], conclusion: &Formula, verdict: &Entailment) -> bool {
    match verdict {
        Entailment::Countermodel(model) => premises.iter().all(|p| p.evaluate(model)) && !conclusion.evaluate(model),
        Entailment::Entailed(refutation) => encoding(premises, conclusion).is_some_and(|cnf| refutation.refutes(&cnf)),
        Entailment::Unknown => false,
    }
}

fn encoding(premises: &[Formula], conclusion: &Formula) -> Option<Cnf> {
    let mut asserted = premises.to_vec();
    asserted.push(Formula::Not(Box::new(conclusion.clone())));
    encode(&asserted)
}

fn users(premises: &[Formula], conclusion: &Formula) -> u32 {
    premises.iter().chain(std::iter::once(conclusion)).map(Formula::variables).max().unwrap_or(0)
}
