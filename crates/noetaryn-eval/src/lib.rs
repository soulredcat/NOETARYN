// SPDX-License-Identifier: Apache-2.0
//! Independent evaluator (docs/evaluation/EVALUATOR.md).
//!
//! The evaluator runs as its own operating-system account. It holds the
//! exam seeds, the exam items and its signing key in a private directory the
//! researcher account cannot read, generates every exam itself after
//! excluding all training exposure, holds out natural-language documents
//! before any training pool is built, scores frozen candidates submitted on
//! standard input, and signs every statement it makes (protocol
//! declarations, exclusions, the sealed exam, scores and decisions) with an
//! OpenSSH Ed25519 key. Decision rules and per-role submission slots are
//! fixed when a protocol is declared, before the exam exists.

pub mod acceptance;
pub mod admission;
pub mod conversation;
pub mod custody;
pub mod exam;
pub mod holdout;
pub mod memory;
pub mod protocol;
pub mod sign;
