// SPDX-License-Identifier: Apache-2.0
//! Explicit operator review and retrieval of procedures.

use std::io::{self, Write};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, MemoryApproval};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::procedure::PROCEDURAL_COMPONENT;
use noetaryn_cognition::semantic::concept_identity;
use noetaryn_store::ObjectStore;
use serde_json::json;

use crate::*;

pub(crate) async fn procedure_cmd(cmd: ProcedureCmd) -> Res<u8> {
    match cmd {
        ProcedureCmd::Import { pg, cas, record, review_status, reviewer, review_evidence, retain_until_unix_ms, jobs } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let approval = MemoryApproval { reviewer, evidence: review_evidence, status: review_status, retain_until_unix_ms };
            print(&json!(catalog.register_procedure(store, record, approval, jobs.jobs).await?))?;
        }
        ProcedureCmd::Info { pg, manifest } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.procedure_info(&manifest).await?))?;
        }
        ProcedureCmd::List { pg, after, limit } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.procedure_inventory(after, limit).await?))?;
        }
        ProcedureCmd::Lookup { pg, task, scan_limit } => {
            let message = CognitiveMessage::new(PROCEDURAL_COMPONENT, Representation::Concept { identity: concept_identity(&task)? })?;
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.lookup_procedures(message, scan_limit).await?))?;
        }
        ProcedureCmd::Export { pg, cas, manifest } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let bytes = catalog.read_procedure(store, &manifest).await?;
            let mut output = io::stdout().lock();
            output.write_all(&bytes)?;
            output.flush()?;
        }
        ProcedureCmd::Revoke { pg, manifest, reviewer, evidence } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let changed = catalog.revoke_procedure(&manifest, &reviewer, &evidence).await?;
            print(&json!({"procedure": manifest, "newly_revoked": changed}))?;
        }
    }
    Ok(0)
}
