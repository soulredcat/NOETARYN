// SPDX-License-Identifier: Apache-2.0
//! Forward-only schema migrations, embedded in the binary and pinned by
//! SHA-256 so an edited migration file can never be applied silently.

use noetaryn_store::Digest;
use tokio_postgres::{Client, GenericClient};

use crate::error::CatalogError;

#[derive(Debug)]
pub struct Migration {
    pub version: u32,
    pub name: &'static str,
    pub sql: &'static str,
    pub pinned_sha256: &'static str,
}

pub const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        name: "0001_catalog.sql",
        sql: include_str!("../../../../db/migrations/0001_catalog.sql"),
        pinned_sha256: "08e66927e9174b621bee581b578156d693e41a1d086481e93c6ea1ea2d2c71d4",
    },
    Migration {
        version: 2,
        name: "0002_integrity.sql",
        sql: include_str!("../../../../db/migrations/0002_integrity.sql"),
        pinned_sha256: "b7eeda46067731c993541ab08a2c4cc53cb7260b860079d450bdb5592e7cfbc8",
    },
    Migration {
        version: 3,
        name: "0003_episodes.sql",
        sql: include_str!("../../../../db/migrations/0003_episodes.sql"),
        pinned_sha256: "c6366f43a1411c2aaa28668fd53a24e29f5530257f6057f3855ed32ad6ee4392",
    },
    Migration {
        version: 4,
        name: "0004_semantic.sql",
        sql: include_str!("../../../../db/migrations/0004_semantic.sql"),
        pinned_sha256: "4d0f34715449bdbcede768c8e52ab7ff8a9e162f26c96e32161257e42d3ca525",
    },
    Migration {
        version: 5,
        name: "0005_procedures.sql",
        sql: include_str!("../../../../db/migrations/0005_procedures.sql"),
        pinned_sha256: "4b8e847f9e8a5fa08686909b8228f9f63718c64944407597455751f34c204100",
    },
    Migration {
        version: 6,
        name: "0006_tombstones.sql",
        sql: include_str!("../../../../db/migrations/0006_tombstones.sql"),
        pinned_sha256: "c8b83d340f8d2e45ac6fbc784248e4fc28a0266f3f161e22d907f640247815ca",
    },
    Migration {
        version: 7,
        name: "0007_admission.sql",
        sql: include_str!("../../../../db/migrations/0007_admission.sql"),
        pinned_sha256: "5d95d88a1e625b5c1830ac95223ae4fe4415a700e0154427e1daaf6065c870ea",
    },
];

pub const LATEST_VERSION: u32 = 7;

/// Session advisory lock that serializes concurrent migrators ("NOETARYN").
const MIGRATION_LOCK: i64 = 0x4E4F_4554_4152_594E;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationReport {
    pub before: u32,
    pub after: u32,
    pub applied: Vec<u32>,
}

pub fn check_pins() -> Result<(), CatalogError> {
    for m in MIGRATIONS {
        if Digest::of(m.sql.as_bytes()).to_hex() != m.pinned_sha256 {
            return Err(CatalogError::MigrationTampered(m.name));
        }
    }
    Ok(())
}

pub async fn current_version(client: &impl GenericClient) -> Result<u32, CatalogError> {
    let exists: bool = client
        .query_one("SELECT to_regclass('noetaryn.schema_migration') IS NOT NULL", &[])
        .await?
        .get(0);
    if !exists {
        return Ok(0);
    }
    let v: Option<i32> = client.query_one("SELECT max(version) FROM noetaryn.schema_migration", &[]).await?.get(0);
    Ok(v.unwrap_or(0).max(0) as u32)
}

/// Applies every pending migration in order. Each migration file is its own
/// transaction; concurrent migrators are serialized by an advisory lock.
pub async fn migrate(client: &mut Client) -> Result<MigrationReport, CatalogError> {
    check_pins()?;
    client.execute("SELECT pg_advisory_lock($1)", &[&MIGRATION_LOCK]).await?;
    let result = apply_pending(client).await;
    if result.is_err() {
        let _ = client.batch_execute("ROLLBACK").await;
    }
    let _ = client.execute("SELECT pg_advisory_unlock($1)", &[&MIGRATION_LOCK]).await;
    result
}

async fn apply_pending(client: &Client) -> Result<MigrationReport, CatalogError> {
    let before = current_version(client).await?;
    if before > LATEST_VERSION {
        return Err(CatalogError::SchemaTooNew { database: before, supported: LATEST_VERSION });
    }
    let mut applied = Vec::new();
    for m in MIGRATIONS.iter().filter(|m| m.version > before) {
        client.batch_execute(m.sql).await?;
        let now = current_version(client).await?;
        if now != m.version {
            return Err(CatalogError::Db {
                code: None,
                message: format!("migration {} left schema at version {now}", m.name),
            });
        }
        applied.push(m.version);
    }
    Ok(MigrationReport { before, after: current_version(client).await?, applied })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_match_embedded_files() {
        check_pins().unwrap();
        assert_eq!(MIGRATIONS.last().unwrap().version, LATEST_VERSION);
        assert!(MIGRATIONS.windows(2).all(|w| w[1].version == w[0].version + 1));
    }
}
