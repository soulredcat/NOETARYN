// SPDX-License-Identifier: Apache-2.0
//! `chat`: a conversation with the Brain on the local GPU, through the
//! conversation pipeline (BRAIN.md): each turn retrieves the catalog's
//! admitted statements, the frozen checkpoint replies, and the reply is
//! assessed before it is shown with its standing and sources.
//!
//! Turns are encoded with the checkpoint's tokenizer v2 and its role tokens.
//! Decoding is incremental: each turn extends one key-value cache, and each
//! token is chosen greedily or drawn by a seeded sampler. Every reply is
//! bounded by the model's context, a number of new tokens and a time; the
//! engine holds one sequence. Conversations are recorded only on request.

mod command;
mod learn;
mod memory;
mod record;
mod session;
#[cfg(test)]
mod tests;

pub use command::*;
use noetaryn_cognition::conversation::{Limits, Sampling};
use learn::*;
pub(crate) use memory::*;
use record::*;
use crate::decoder::Sampler;
use session::*;
