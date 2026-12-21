// SPDX-License-Identifier: Apache-2.0
//! Approved memory registrations committed with their artifact manifests.

use noetaryn_store::{Digest, ManifestKind};
use tokio_postgres::Transaction;

use crate::error::CatalogError;
use super::episodes::EpisodeRegistration;
use super::semantic::SemanticRegistration;
use super::procedure::ProcedureRegistration;

pub(super) enum MemoryRegistration<'a> {
    Episode(&'a EpisodeRegistration),
    Semantic(&'a SemanticRegistration),
    Procedure(&'a ProcedureRegistration),
}

impl MemoryRegistration<'_> {
    pub(super) fn kind(&self) -> ManifestKind {
        match self {
            Self::Episode(_) => ManifestKind::Episode,
            Self::Semantic(_) => ManifestKind::Semantic,
            Self::Procedure(_) => ManifestKind::Procedure,
        }
    }

    pub(super) async fn check_parents(&self, tx: &Transaction<'_>) -> Result<(), CatalogError> {
        match self {
            Self::Episode(episode) => episode.check_parent(tx).await,
            Self::Semantic(claim) => claim.check_parents(tx).await,
            Self::Procedure(procedure) => procedure.check_parents(tx).await,
        }
    }

    pub(super) async fn record(&self, tx: &Transaction<'_>, manifest: Digest) -> Result<(), CatalogError> {
        match self {
            Self::Episode(episode) => episode.record(tx, manifest).await,
            Self::Semantic(claim) => claim.record(tx, manifest).await,
            Self::Procedure(procedure) => procedure.record(tx, manifest).await,
        }
    }
}
