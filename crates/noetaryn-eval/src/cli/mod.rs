// SPDX-License-Identifier: Apache-2.0
//! Commands of the evaluator binary, with their arguments, the declared
//! protocol state, held-out pools, signed logs, candidates of either
//! architecture family and shared helpers.

mod args;
mod candidate;
mod common;
mod conversation;
mod declared;
mod dispatch;
mod log;
mod memory;
mod pools;
mod verify;

use candidate::Score;
use noetaryn_learn::evaluation::candidate::Candidate;
use common::*;
use declared::*;
use verify::*;

pub(crate) use args::*;
pub(crate) use dispatch::run;
