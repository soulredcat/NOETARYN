// SPDX-License-Identifier: Apache-2.0
//! The protocol document's format name and the bounds on its answers,
//! items, documents and submission slots.

pub const PROTOCOL_FORMAT: &str = "noetaryn.evaluation-protocol";
pub const MAX_ANSWER_TOKENS: usize = 64;
pub const MAX_ITEMS_PER_FAMILY: usize = 100_000;
pub const MAX_DOCUMENTS: usize = 100_000;
pub const MAX_SLOTS: u32 = 64;
