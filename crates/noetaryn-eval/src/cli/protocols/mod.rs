// SPDX-License-Identifier: Apache-2.0
//! Protocols that score a frozen conversational candidate on sealed,
//! examiner-side sessions:
//! - `conversation`: the B1 conversation protocol;
//! - `acceptance`: the Phase 1 usability acceptance protocol.

pub(super) mod acceptance;
pub(super) mod conversation;
