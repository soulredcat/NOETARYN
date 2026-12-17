// SPDX-License-Identifier: Apache-2.0
//! Commands of the evaluator binary, with their arguments, the declared
//! protocol state and shared helpers.

mod args;
mod common;
mod declared;
mod dispatch;
mod verify;

use common::*;
use declared::*;
use verify::*;

pub(crate) use args::*;
pub(crate) use dispatch::run;
