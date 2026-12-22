// SPDX-License-Identifier: Apache-2.0
//! Propositional formulas and their Tseitin encoding (Tseitin, 1968). Every
//! compound subformula gets a fresh variable tied to it by an equivalence, so
//! the clause set has a model exactly when the formulas do, and every model
//! of the clauses restricts to a model of the formulas. User variable `v` is
//! the literal `v + 1`; fresh variables follow the user variables. The
//! encoding is deterministic, so a checker rebuilds the same clauses.

use serde::{Deserialize, Serialize};

/// A propositional formula over variables numbered from zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Formula {
    Var(u32),
    Not(Box<Formula>),
    And(Vec<Formula>),
    Or(Vec<Formula>),
    Implies(Box<Formula>, Box<Formula>),
    Iff(Box<Formula>, Box<Formula>),
}

/// The most variables an encoding may hold, so that every literal fits an
/// `i32` with room to negate it.
pub const MAX_VARIABLES: u32 = 1 << 24;

impl Formula {
    /// The value under `model`; variables beyond it are false.
    pub fn evaluate(&self, model: &[bool]) -> bool {
        match self {
            Formula::Var(v) => model.get(*v as usize).copied().unwrap_or(false),
            Formula::Not(f) => !f.evaluate(model),
            Formula::And(fs) => fs.iter().all(|f| f.evaluate(model)),
            Formula::Or(fs) => fs.iter().any(|f| f.evaluate(model)),
            Formula::Implies(a, b) => !a.evaluate(model) || b.evaluate(model),
            Formula::Iff(a, b) => a.evaluate(model) == b.evaluate(model),
        }
    }

    /// One more than the largest variable it names, zero if it names none.
    pub fn variables(&self) -> u32 {
        match self {
            Formula::Var(v) => v.saturating_add(1),
            Formula::Not(f) => f.variables(),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().map(Formula::variables).max().unwrap_or(0),
            Formula::Implies(a, b) | Formula::Iff(a, b) => a.variables().max(b.variables()),
        }
    }
}

/// A clause set: `variables` variables numbered from one, and clauses of
/// non-zero literals, each sorted and without repeats.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cnf {
    pub variables: u32,
    pub clauses: Vec<Vec<i32>>,
}

/// The clause set asserting every formula of `asserted`, or `None` if it
/// would need more than `MAX_VARIABLES` variables.
pub fn encode(asserted: &[Formula]) -> Option<Cnf> {
    let users = asserted.iter().map(Formula::variables).max().unwrap_or(0);
    if users > MAX_VARIABLES {
        return None;
    }
    let mut encoder = Encoder { next: users, clauses: Vec::new() };
    for formula in asserted {
        let top = encoder.literal(formula)?;
        encoder.clause(vec![top]);
    }
    Some(Cnf { variables: encoder.next, clauses: encoder.clauses })
}

/// A clause sorted and without repeated literals.
pub(crate) fn normalized(mut clause: Vec<i32>) -> Vec<i32> {
    clause.sort_unstable();
    clause.dedup();
    clause
}

struct Encoder {
    next: u32,
    clauses: Vec<Vec<i32>>,
}

impl Encoder {
    fn fresh(&mut self) -> Option<i32> {
        if self.next >= MAX_VARIABLES {
            return None;
        }
        self.next += 1;
        Some(self.next as i32)
    }

    fn clause(&mut self, literals: Vec<i32>) {
        self.clauses.push(normalized(literals));
    }

    /// The literal equivalent to `formula`, adding the clauses that tie it.
    fn literal(&mut self, formula: &Formula) -> Option<i32> {
        Some(match formula {
            Formula::Var(v) if *v < MAX_VARIABLES => *v as i32 + 1,
            Formula::Var(_) => return None,
            Formula::Not(f) => -self.literal(f)?,
            Formula::And(fs) => {
                let parts = fs.iter().map(|f| self.literal(f)).collect::<Option<Vec<_>>>()?;
                let g = self.fresh()?;
                for &p in &parts {
                    self.clause(vec![-g, p]);
                }
                self.clause(std::iter::once(g).chain(parts.iter().map(|p| -p)).collect());
                g
            }
            Formula::Or(fs) => {
                let parts = fs.iter().map(|f| self.literal(f)).collect::<Option<Vec<_>>>()?;
                let g = self.fresh()?;
                for &p in &parts {
                    self.clause(vec![g, -p]);
                }
                self.clause(std::iter::once(-g).chain(parts.iter().copied()).collect());
                g
            }
            Formula::Implies(a, b) => {
                let (a, b) = (self.literal(a)?, self.literal(b)?);
                let g = self.fresh()?;
                self.clause(vec![g, a]);
                self.clause(vec![g, -b]);
                self.clause(vec![-g, -a, b]);
                g
            }
            Formula::Iff(a, b) => {
                let (a, b) = (self.literal(a)?, self.literal(b)?);
                let g = self.fresh()?;
                self.clause(vec![-g, -a, b]);
                self.clause(vec![-g, a, -b]);
                self.clause(vec![g, a, b]);
                self.clause(vec![g, -a, -b]);
                g
            }
        })
    }
}
