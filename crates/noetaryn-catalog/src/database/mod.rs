// SPDX-License-Identifier: Apache-2.0
//! PostgreSQL access: connection specifications and transport security
//! ([`connection`]), embedded forward-only migrations ([`migrations`]) and,
//! for tests, ephemeral native clusters ([`testcluster`]).

pub mod connection;
pub mod migrations;
#[cfg(feature = "test-cluster")]
pub mod testcluster;
