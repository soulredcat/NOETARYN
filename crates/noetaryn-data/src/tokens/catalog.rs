// SPDX-License-Identifier: Apache-2.0
//! Rights of derived objects. A derived object was never acquired: its
//! acquisition time is the epoch, and the sources of its pool carry theirs.

use std::sync::Arc;
use std::time::UNIX_EPOCH;

use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus};
use noetaryn_store::{Digest, LocalCas};

use crate::source::Result;

/// Fails unless the input manifests and all of their data ancestors are admitted.
pub(crate) async fn require_admitted(db: &Catalog, inputs: &[Digest]) -> Result<()> {
    for d in inputs {
        if !db.manifest_admitted(d).await? {
            return Err(format!("manifest {d} or its lineage is not admitted").into());
        }
    }
    Ok(())
}

/// Registers derived objects with rights inherited from the pool they come from.
pub(crate) async fn derive(db: &mut Catalog, cas: &Arc<LocalCas>, objects: &[Digest], pool: Digest, transform: &str) -> Result<()> {
    require_admitted(db, &[pool]).await?;
    for (index, &object) in objects.iter().enumerate() {
        if objects.len() >= 100 && index.is_multiple_of(100) {
            eprintln!("{transform}: cataloging object {} of {}", index + 1, objects.len());
        }
        db.register_object(cas.clone(), object).await?;
        db.ensure_provenance(&ProvenanceRecord {
            object,
            source_id: format!("b1/{pool}/{transform}"),
            acquired_at: UNIX_EPOCH,
            rights_status: RightsStatus::Approved,
            rights_evidence: format!("Inherited B1 rights from admitted pool {pool}"),
            transform_version: transform.into(),
            reviewer: None,
        })
        .await?;
        if !db.object_admitted(&object).await? {
            return Err("derived object has a conflicting rights decision".into());
        }
    }
    require_admitted(db, &[pool]).await?;
    Ok(())
}
