// SPDX-License-Identifier: Apache-2.0
//! Consistent backups, non-destructive restores and propagation of legal
//! deletions.
//!
//! A backup is taken at one catalog snapshot: a read-only REPEATABLE READ
//! transaction exports its snapshot, `pg_dump --snapshot` dumps exactly that
//! state, and the object list streamed from the same transaction drives a
//! verified copy of every referenced object that is not tombstoned into a
//! fresh CAS. Layout:
//!
//! ```text
//! <backup>/catalog.pgdump   pg_dump custom format, schema noetaryn only
//! <backup>/cas/             LocalCas with every cataloged, untombstoned object
//! <backup>/BACKUP.json      canonical manifest: dump digest, counts, versions
//! <backup>/ERASURES.jsonl   legal deletions propagated after the backup (optional)
//! ```
//!
//! Restore refuses targets that already contain a catalog, checks the dump
//! digest, restores in one transaction, migrates the restored catalog
//! forward, applies the propagated legal deletions and re-verifies every
//! copied object.

mod erasures;
mod restore;
mod snapshot;

pub use erasures::{propagate_erasures, ErasureReport};
pub use restore::{restore, RestoreReport};
pub use snapshot::{backup, read_backup_manifest, BackupManifest};
