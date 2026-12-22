// SPDX-License-Identifier: Apache-2.0
use noetaryn_store::{CasError, Digest, ManifestError};

#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("database error{}: {message}", code.as_deref().map(|c| format!(" [{c}]")).unwrap_or_default())]
    Db { code: Option<String>, message: String },
    #[error("refusing unencrypted connection to non-loopback host {0:?}; use a Unix socket or a loopback address")]
    InsecureTransport(String),
    #[error("invalid connection settings: {0}")]
    Config(String),
    #[error(transparent)]
    Cas(#[from] CasError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("migration {0} differs from its pinned SHA-256; refusing to apply a modified migration")]
    MigrationTampered(&'static str),
    #[error("database schema version {database} is newer than this binary supports ({supported})")]
    SchemaTooNew { database: u32, supported: u32 },
    #[error("catalog schema version is {found}, required {required}; run `noetaryn-store catalog migrate`")]
    SchemaOutdated { found: u32, required: u32 },
    #[error("unknown parent manifest {0}")]
    UnknownParent(Digest),
    #[error("segment entry {0} is not a published manifest")]
    UnknownSegment(Digest),
    #[error("{count} object(s) lack approved rights for a dataset manifest (first: {first})")]
    RightsNotApproved { count: usize, first: Digest },
    #[error("object {digest}: expected {expected} bytes, found {actual}")]
    SizeConflict { digest: Digest, expected: u64, actual: u64 },
    #[error("object {0} is missing from the object store")]
    MissingObject(Digest),
    #[error("object {0} failed verification and was quarantined")]
    CorruptObject(Digest),
    #[error("object {0} has a conflicting physical representation in the catalog")]
    RepresentationConflict(Digest),
    #[error("manifest {0} is already cataloged with different metadata")]
    ManifestConflict(Digest),
    #[error("episode: {0}")]
    Episode(String),
    #[error("semantic memory: {0}")]
    Semantic(String),
    #[error("reviewed memory: {0}")]
    ReviewedMemory(String),
    #[error("procedural memory: {0}")]
    Procedure(String),
    #[error("tombstoned by a legal deletion: {0}")]
    Tombstoned(String),
    #[error("legal deletion refused: {0}")]
    TombstoneRefused(String),
    #[error("append-only violation: {0}")]
    AppendOnly(String),
    #[error("lineage cycle rejected: {0}")]
    LineageCycle(String),
    #[error("{tool} failed ({status}): {stderr}")]
    Tool { tool: String, status: String, stderr: String },
    #[error("backup: {0}")]
    Backup(String),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("background task failed: {0}")]
    Task(String),
}

impl From<tokio_postgres::Error> for CatalogError {
    fn from(e: tokio_postgres::Error) -> Self {
        if let Some(db) = e.as_db_error() {
            let code = db.code().code().to_owned();
            let mut message = db.message().to_owned();
            if let Some(detail) = db.detail() {
                message.push_str(" (");
                message.push_str(detail);
                message.push(')');
            }
            return match code.as_str() {
                "NTA01" => Self::AppendOnly(message),
                "NTL01" => Self::LineageCycle(message),
                "NTT01" => Self::TombstoneRefused(message),
                "NTT02" => Self::Tombstoned(message),
                _ => Self::Db { code: Some(code), message },
            };
        }
        let mut message = e.to_string();
        let mut source = std::error::Error::source(&e);
        while let Some(s) = source {
            message.push_str(": ");
            message.push_str(&s.to_string());
            source = s.source();
        }
        Self::Db { code: None, message }
    }
}

impl From<tokio::task::JoinError> for CatalogError {
    fn from(e: tokio::task::JoinError) -> Self {
        Self::Task(e.to_string())
    }
}

pub(crate) fn bad_row(what: impl std::fmt::Display) -> CatalogError {
    CatalogError::Db { code: None, message: format!("unexpected catalog row: {what}") }
}
