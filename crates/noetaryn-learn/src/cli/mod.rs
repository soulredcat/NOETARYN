// SPDX-License-Identifier: Apache-2.0
//! Commands of the `noetaryn-learn` binary: one module per command, with
//! the arguments and shared helpers beside them.

mod args;
mod common;
mod conditioning;
mod dispatch;
mod gpu_check;
mod inspect_dialogue;
mod probe;
#[cfg(test)]
mod tests;
mod train;
mod validate_corpus;
mod verdict;

use args::*;
use common::*;
use train::*;
use verdict::*;

pub(crate) use args::Cli;
pub(crate) use dispatch::run;
