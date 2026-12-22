// SPDX-License-Identifier: Apache-2.0
//! First-order rule bases in the style of ProofWriter, under the closed or
//! the open world:
//! - `theory`: terms, literals, rules, the domain and the strata;
//! - `closure`: the least-depth closure, answers and their proofs;
//! - `check`: proof replay and verdict certification.

mod check;
mod closure;
mod theory;

pub use check::certifies;
pub use closure::{close, Answer, Closure, Derivation, Proof, Verdict};
pub use theory::{Atom, Literal, Rule, RuleError, Term, Theory, World};

#[cfg(test)]
mod tests;
