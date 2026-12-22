// SPDX-License-Identifier: Apache-2.0
//! Propositional entailment with certificates:
//! - `formula`: formulas, their values, and the deterministic Tseitin
//!   encoding into clauses;
//! - `dpll`: the search, which answers with a model or a tree-resolution
//!   refutation within a node budget;
//! - `proof`: refutations and their checker;
//! - `entail`: entailment verdicts and their independent certification.

mod dpll;
mod entail;
mod formula;
mod proof;

pub use entail::*;
pub use formula::{encode, Cnf, Formula, MAX_VARIABLES};
pub use proof::{Refutation, Step};
