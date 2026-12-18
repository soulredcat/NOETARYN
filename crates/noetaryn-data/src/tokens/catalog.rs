// SPDX-License-Identifier: Apache-2.0
//! Rights of derived objects. A derived object was never acquired: its
//! acquisition time is the epoch, and the sources of its pool carry theirs.

use std::sync::Arc;
use std::time::UNIX_EPOCH;

use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus};
use noetaryn_store::{Digest, LocalCas, ObjectRef};

use crate::source::Result;

/// Fails unless every input object is still admitted.
pub(super) async fn require_admitted(db: &Catalog, inputs: &[ObjectRef]) -> Result<()> {
    for r in inputs {
        if !db.object_admitted(&r.sha256).await? {
            return Err(format!("input {} ({}) is not admitted", r.sha256, r.role).into());
        }
    }
    Ok(())
}

/// Registers derived objects with rights inherited from the training pool.
pub(super) async fn derive(db: &mut Catalog, cas: &Arc<LocalCas>, objects: &[Digest], pool: Digest, transform: &str) -> Result<()> {
    for &object in objects {
        db.register_object(cas.clone(), object).await?;
        db.ensure_provenance(&ProvenanceRecord {
            object,
            source_id: format!("b1/{pool}/{transform}"),
            acquired_at: UNIX_EPOCH,
            rights_status: RightsStatus::Approved,
            rights_evidence: format!("Inherited B1 rights from admitted training pool {pool}"),
            transform_version: transform.into(),
            reviewer: None,
        })
        .await?;
        if !db.object_admitted(&object).await? {
            return Err("derived object has a conflicting rights decision".into());
        }
    }
    Ok(())
}
