// SPDX-License-Identifier: Apache-2.0
//! Exact engines of knowledge verification (docs/research/VERIFICATION.md,
//! BRAIN.md "Knowledge verification"). Truth comes from exact checks, never
//! from a neural prediction, and every verdict carries a certificate that an
//! independent checker replays:
//! - `arith`: rational numbers in lowest terms with checked 128-bit
//!   operations, arithmetic claims and their replayable traces;
//! - `time`: half-open validity intervals, Allen's thirteen relations, and
//!   the separation of contradiction, succession and different context;
//! - `argue`: the grounded labelling of an abstract argumentation framework,
//!   whose undecided arguments are the disputed claims;
//! - `logic`: propositional entailment through a Tseitin encoding and a DPLL
//!   search that returns models or tree-resolution refutations;
//! - `rules`: first-order rule bases under the closed or the open world, with
//!   least-depth proofs;
//! - `support`: claim statuses decided from strengths by preference-based
//!   argumentation, and V2's strengths, support discounted for the
//!   dependence between sources;
//! - `world`: the claim world of the verification gate, generated from seeds
//!   with truth decided by these engines.
//!
//! An engine that cannot decide within its domain or budget says so: an
//! overflow, a division by zero or an exhausted search is unknown, never a
//! guess.

pub mod argue;
pub mod arith;
pub mod logic;
pub mod rules;
pub mod support;
pub mod time;
pub mod world;

#[cfg(test)]
mod tests;
