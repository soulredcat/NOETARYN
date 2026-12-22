// SPDX-License-Identifier: Apache-2.0
//! The closure of a rule base: every literal it derives, each with a
//! derivation of least depth. A fact has depth zero; a rule instance has one
//! more than its deepest premise. Strata are closed in order, so negation as
//! failure reads only completed strata; within a stratum, depths are relaxed
//! to a fixed point (a Bellman–Ford iteration over the rule hypergraph), so
//! each premise of a recorded derivation is strictly shallower than its
//! conclusion and proofs are acyclic. Substitutions are enumerated in a fixed
//! order, so the closure and every proof are deterministic.

use super::theory::{Literal, RuleError, Theory, World};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One step of a proof: a fact, or an instance of a rule whose premises are
/// earlier steps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Derivation {
    pub literal: Literal,
    /// The rule applied, `None` for a fact.
    pub rule: Option<usize>,
    /// The constant of each rule variable.
    pub substitution: Vec<u32>,
    /// The steps that prove the body literals that need proof, in body order.
    pub premises: Vec<usize>,
}

/// A proof: its last step is the literal proved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof {
    pub steps: Vec<Derivation>,
}

/// The answer to a ground query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Answer {
    True,
    False,
    /// Open world only: neither the query nor its negation is derived.
    Unknown,
    /// Open world only: both are derived.
    Inconsistent,
}

/// An answer and its proofs: of the query for `True`; of its negation for
/// `False`, except a closed-world failure, which has none; of both, query
/// first, for `Inconsistent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    pub answer: Answer,
    pub proofs: Vec<Proof>,
}

#[derive(Clone, Debug)]
struct Best {
    depth: u32,
    rule: Option<usize>,
    substitution: Vec<u32>,
}

/// Everything a theory derives under one reading of missing facts.
#[derive(Clone, Debug)]
pub struct Closure {
    theory: Theory,
    world: World,
    derived: BTreeMap<Literal, Best>,
}

/// Closes `theory` under `world`, trying at most `budget` rule instances.
pub fn close(theory: &Theory, world: World, budget: u64) -> Result<Closure, RuleError> {
    let strata = theory.strata(world)?;
    let domain = theory.domain();
    let mut closure = Closure { theory: theory.clone(), world, derived: BTreeMap::new() };
    for fact in &theory.facts {
        closure.derived.entry(fact.clone()).or_insert(Best { depth: 0, rule: None, substitution: Vec::new() });
    }
    let mut tried = 0u64;
    for stratum in 0..=strata.iter().copied().max().unwrap_or(0) {
        let rules: Vec<usize> = (0..theory.rules.len()).filter(|&r| strata[theory.rules[r].head.atom.predicate as usize] == stratum).collect();
        loop {
            let mut changed = false;
            for &r in &rules {
                let k = theory.rules[r].variables() as usize;
                if k > 0 && domain.is_empty() {
                    continue;
                }
                let mut odometer = vec![0usize; k];
                loop {
                    tried += 1;
                    if tried > budget {
                        return Err(RuleError::Exhausted);
                    }
                    let substitution: Vec<u32> = odometer.iter().map(|&i| domain[i]).collect();
                    if let Some(depth) = closure.instance_depth(r, &substitution) {
                        let head = theory.rules[r].head.ground(&substitution).expect("every rule variable has a value");
                        if closure.derived.get(&head).is_none_or(|b| depth < b.depth) {
                            closure.derived.insert(head, Best { depth, rule: Some(r), substitution });
                            changed = true;
                        }
                    }
                    let Some(at) = odometer.iter().rposition(|&i| i + 1 < domain.len()) else { break };
                    odometer[at] += 1;
                    odometer[at + 1..].fill(0);
                }
            }
            if !changed {
                break;
            }
        }
    }
    Ok(closure)
}

impl Closure {
    /// True if the closure holds `literal`.
    pub fn derives(&self, literal: &Literal) -> bool {
        self.derived.contains_key(literal)
    }

    /// The answer to a ground query, `None` if it has a variable.
    pub fn answer(&self, query: &Literal) -> Option<Verdict> {
        if !query.is_ground() {
            return None;
        }
        let (yes, no) = (self.derives(query), self.derives(&query.complement()));
        let proof = |l: &Literal| self.proof(l);
        Some(match self.world {
            World::Closed => {
                let atom = Literal { positive: true, atom: query.atom.clone() };
                let held = self.derives(&atom);
                match (query.positive, held) {
                    (true, true) => Verdict { answer: Answer::True, proofs: vec![proof(query)] },
                    (true, false) => Verdict { answer: Answer::False, proofs: Vec::new() },
                    (false, true) => Verdict { answer: Answer::False, proofs: vec![proof(&atom)] },
                    (false, false) => Verdict { answer: Answer::True, proofs: Vec::new() },
                }
            }
            World::Open => match (yes, no) {
                (true, true) => Verdict { answer: Answer::Inconsistent, proofs: vec![proof(query), proof(&query.complement())] },
                (true, false) => Verdict { answer: Answer::True, proofs: vec![proof(query)] },
                (false, true) => Verdict { answer: Answer::False, proofs: vec![proof(&query.complement())] },
                (false, false) => Verdict { answer: Answer::Unknown, proofs: Vec::new() },
            },
        })
    }

    /// The depth of a rule instance whose body holds, or `None`.
    fn instance_depth(&self, rule: usize, substitution: &[u32]) -> Option<u32> {
        let mut depth = 0;
        for l in &self.theory.rules[rule].body {
            let g = l.ground(substitution)?;
            if self.world == World::Closed && !g.positive {
                if self.derives(&g.complement()) {
                    return None;
                }
            } else {
                depth = depth.max(self.derived.get(&g)?.depth);
            }
        }
        Some(depth + 1)
    }

    /// A least-depth proof of a derived literal.
    fn proof(&self, goal: &Literal) -> Proof {
        let mut proof = Proof { steps: Vec::new() };
        self.emit(goal, &mut proof, &mut BTreeMap::new());
        proof
    }

    fn emit(&self, literal: &Literal, proof: &mut Proof, placed: &mut BTreeMap<Literal, usize>) -> usize {
        if let Some(&at) = placed.get(literal) {
            return at;
        }
        let best = &self.derived[literal];
        let premises = match best.rule {
            None => Vec::new(),
            Some(r) => self.theory.rules[r]
                .body
                .iter()
                .filter(|l| l.positive || self.world == World::Open)
                .map(|l| self.emit(&l.ground(&best.substitution).expect("a recorded instance is ground"), proof, placed))
                .collect(),
        };
        proof.steps.push(Derivation { literal: literal.clone(), rule: best.rule, substitution: best.substitution.clone(), premises });
        placed.insert(literal.clone(), proof.steps.len() - 1);
        proof.steps.len() - 1
    }
}
