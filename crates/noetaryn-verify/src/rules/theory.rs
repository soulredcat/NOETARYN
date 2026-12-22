// SPDX-License-Identifier: Apache-2.0
//! Rule bases in the style of ProofWriter (Tafjord et al., Findings of ACL
//! 2021): ground facts, and function-free rules whose variables range over
//! the constants the theory names. Under the closed world, facts and heads
//! are positive and a negative body literal is negation as failure, so the
//! predicates must stratify. Under the open world, facts and heads may be
//! negative, and a negative body literal needs its negation derived.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A rule variable or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Term {
    Var(u32),
    Const(u32),
}

/// A predicate applied to terms.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Atom {
    pub predicate: u32,
    pub args: Vec<Term>,
}

/// An atom or its negation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Literal {
    pub positive: bool,
    pub atom: Atom,
}

impl Literal {
    /// The same atom with the other sign.
    pub fn complement(&self) -> Self {
        Self { positive: !self.positive, atom: self.atom.clone() }
    }

    /// True if no argument is a variable.
    pub fn is_ground(&self) -> bool {
        self.atom.args.iter().all(|t| matches!(t, Term::Const(_)))
    }

    /// The literal with each variable `v` replaced by `substitution[v]`, or
    /// `None` if a variable has no value.
    pub fn ground(&self, substitution: &[u32]) -> Option<Literal> {
        let args = self.atom.args.iter().map(|t| match *t {
            Term::Var(v) => substitution.get(v as usize).map(|&c| Term::Const(c)),
            c => Some(c),
        });
        Some(Literal { positive: self.positive, atom: Atom { predicate: self.atom.predicate, args: args.collect::<Option<_>>()? } })
    }
}

/// `head` holds for every substitution that makes the whole `body` hold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rule {
    pub head: Literal,
    pub body: Vec<Literal>,
}

impl Rule {
    /// One more than the largest variable the rule names.
    pub fn variables(&self) -> u32 {
        std::iter::once(&self.head)
            .chain(&self.body)
            .flat_map(|l| &l.atom.args)
            .filter_map(|t| match t {
                Term::Var(v) => Some(v + 1),
                Term::Const(_) => None,
            })
            .max()
            .unwrap_or(0)
    }
}

/// How a missing fact is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum World {
    /// What cannot be derived is false.
    Closed,
    /// What cannot be derived, nor its negation, is unknown.
    Open,
}

/// A rule base.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Theory {
    pub facts: Vec<Literal>,
    pub rules: Vec<Rule>,
}

/// Why a theory cannot be closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuleError {
    /// A fact with a variable.
    NonGroundFact,
    /// A negative fact or head under the closed world.
    NegativeConclusion,
    /// A predicate used with two arities.
    Arity,
    /// The closed world needs every cycle of the predicate graph to be free
    /// of negation.
    NotStratified,
    /// The step budget ran out.
    Exhausted,
}

impl Theory {
    /// The constants the theory names, which every variable ranges over.
    pub fn domain(&self) -> Vec<u32> {
        let rules = self.rules.iter().flat_map(|r| std::iter::once(&r.head).chain(&r.body));
        let constants: BTreeSet<u32> = self
            .facts
            .iter()
            .chain(rules)
            .flat_map(|l| &l.atom.args)
            .filter_map(|t| match t {
                Term::Const(c) => Some(*c),
                Term::Var(_) => None,
            })
            .collect();
        constants.into_iter().collect()
    }

    /// The stratum of each predicate: rules for stratum `s` read negatively
    /// only predicates of lower strata. Under the open world every
    /// predicate is in stratum zero.
    pub fn strata(&self, world: World) -> Result<Vec<u32>, RuleError> {
        let literals = || self.facts.iter().chain(self.rules.iter().flat_map(|r| std::iter::once(&r.head).chain(&r.body)));
        let predicates = literals().map(|l| l.atom.predicate + 1).max().unwrap_or(0) as usize;
        let mut arity = vec![None; predicates];
        for l in literals() {
            let slot = &mut arity[l.atom.predicate as usize];
            if slot.is_some_and(|a| a != l.atom.args.len()) {
                return Err(RuleError::Arity);
            }
            *slot = Some(l.atom.args.len());
        }
        if self.facts.iter().any(|f| !f.is_ground()) {
            return Err(RuleError::NonGroundFact);
        }
        let mut stratum = vec![0u32; predicates];
        if world == World::Open {
            return Ok(stratum);
        }
        if self.facts.iter().chain(self.rules.iter().map(|r| &r.head)).any(|l| !l.positive) {
            return Err(RuleError::NegativeConclusion);
        }
        // Raise strata to a fixed point; a stratum above the number of
        // predicates means a cycle through negation.
        loop {
            let mut changed = false;
            for rule in &self.rules {
                let head = rule.head.atom.predicate as usize;
                for l in &rule.body {
                    let need = stratum[l.atom.predicate as usize] + u32::from(!l.positive);
                    if stratum[head] < need {
                        stratum[head] = need;
                        changed = true;
                        if need as usize > predicates {
                            return Err(RuleError::NotStratified);
                        }
                    }
                }
            }
            if !changed {
                return Ok(stratum);
            }
        }
    }
}
