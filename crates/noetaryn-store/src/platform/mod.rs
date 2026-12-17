// SPDX-License-Identifier: Apache-2.0
//! Operating-system primitives ([`sys`]: locks, durable renames, no-follow
//! opens) and the thread-parallel helpers ([`parallel`]).

pub mod parallel;
pub mod sys;
