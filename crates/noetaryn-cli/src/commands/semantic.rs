// SPDX-License-Identifier: Apache-2.0
//! Explicit operator review and retrieval of semantic statements.

use std::io::{self, Write};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, SemanticApproval};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::{SEMANTIC_COMPONENT, concept_identity};
use noetaryn_store::ObjectStore;
use serde_json::json;

use crate::*;

pub(crate) async fn semantic_cmd(cmd: SemanticCmd) -> Res<u8> {
    match cmd {
        SemanticCmd::Import { pg, cas, record, review_status, reviewer, review_evidence, retain_until_unix_ms, jobs } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let approval = SemanticApproval { reviewer, evidence: review_evidence, status: review_status, retain_until_unix_ms };
            print(&json!(catalog.register_semantic(store, record, approval, jobs.jobs).await?))?;
        }
        SemanticCmd::Info { pg, manifest } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.semantic_info(&manifest).await?))?;
        }
        SemanticCmd::List { pg, after, limit } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.semantic_inventory(after, limit).await?))?;
        }
        SemanticCmd::Related { pg, concept, scan_limit } => {
            let message = CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity: concept_identity(&concept)? })?;
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.related_semantic(message, scan_limit).await?))?;
        }
        SemanticCmd::Associate { pg, concept, depth_limit, scan_limit } => {
            let message = CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity: concept_identity(&concept)? })?;
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.associate_semantic(message, depth_limit, scan_limit).await?))?;
        }
        SemanticCmd::Export { pg, cas, manifest } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let bytes = catalog.read_semantic(store, &manifest).await?;
            let mut output = io::stdout().lock();
            output.write_all(&bytes)?;
            output.flush()?;
        }
        SemanticCmd::Revoke { pg, manifest, reviewer, evidence } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let changed = catalog.revoke_semantic(&manifest, &reviewer, &evidence).await?;
            print(&json!({"claim": manifest, "newly_revoked": changed}))?;
        }
    }
    Ok(0)
}
