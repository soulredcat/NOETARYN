// SPDX-License-Identifier: Apache-2.0
//! Tree-resolution refutations. Each step is an input clause or the
//! resolvent of two earlier steps on a pivot variable; a refutation is valid
//! when its last step is the empty clause. Resolution is sound, so a valid
//! refutation proves the input clauses unsatisfiable. The checker recomputes
//! every clause from the input alone and trusts nothing the solver recorded.

use super::formula::{normalized, Cnf};
use serde::{Deserialize, Serialize};

/// One step of a refutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    /// The input clause at this index.
    Input(usize),
    /// The resolvent of two earlier steps on a variable.
    Resolve { left: usize, right: usize, pivot: u32 },
}

/// A refutation of a clause set: its last step is the empty clause.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refutation {
    pub steps: Vec<Step>,
}

impl Refutation {
    /// True if every step is an input clause of `cnf` or a resolvent of two
    /// earlier steps, and the last step is the empty clause.
    pub fn refutes(&self, cnf: &Cnf) -> bool {
        let mut derived: Vec<Vec<i32>> = Vec::with_capacity(self.steps.len());
        for (at, step) in self.steps.iter().enumerate() {
            let clause = match *step {
                Step::Input(i) => match cnf.clauses.get(i) {
                    Some(c) => normalized(c.clone()),
                    None => return false,
                },
                Step::Resolve { left, right, pivot } if left < at && right < at => {
                    match resolvent(&derived[left], &derived[right], pivot) {
                        Some(c) => c,
                        None => return false,
                    }
                }
                Step::Resolve { .. } => return false,
            };
            derived.push(clause);
        }
        derived.last().is_some_and(Vec::is_empty)
    }
}

/// The resolvent of two sorted clauses on `pivot`, or `None` unless one holds
/// the pivot positively and the other negatively.
pub(crate) fn resolvent(a: &[i32], b: &[i32], pivot: u32) -> Option<Vec<i32>> {
    let p = i32::try_from(pivot).ok().filter(|&p| p > 0)?;
    let has = |c: &[i32], l: i32| c.binary_search(&l).is_ok();
    if !((has(a, p) && has(b, -p)) || (has(a, -p) && has(b, p))) {
        return None;
    }
    let merged = a.iter().chain(b).copied().filter(|l| l.unsigned_abs() != pivot).collect();
    Some(normalized(merged))
}
