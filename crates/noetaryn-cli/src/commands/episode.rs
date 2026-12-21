// SPDX-License-Identifier: Apache-2.0
//! Explicit operator commands for episodic memory approval and access.

use std::io::{self, Write};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, EpisodeApproval, EpisodeSearchLimits};
use noetaryn_store::ObjectStore;
use serde_json::json;

use crate::*;

pub(crate) async fn episode_cmd(cmd: EpisodeCmd) -> Res<u8> {
    match cmd {
        EpisodeCmd::Import { pg, cas, record, checkpoint_manifest, reviewer, approval_evidence,
            retain_until_unix_ms, max_line_bytes, jobs } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let approval = EpisodeApproval { reviewer, evidence: approval_evidence, retain_until_unix_ms };
            let receipt = catalog.register_episode(store, record, checkpoint_manifest, approval, max_line_bytes, jobs.jobs).await?;
            print(&json!(receipt))?;
        }
        EpisodeCmd::Info { pg, manifest } => {
            let catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.episode_info(&manifest).await?))?;
        }
        EpisodeCmd::List { pg, limit } => {
            let catalog = Catalog::open(&pg.spec()?).await?;
            print(&json!(catalog.active_episodes(limit).await?))?;
        }
        EpisodeCmd::Search { pg, cas, query, scan_limit, top, max_line_bytes, max_scan_bytes } => {
            let catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let result = if max_scan_bytes.is_some() {
                catalog.search_episodes_bounded(store, &query, EpisodeSearchLimits {
                    scan_limit, top, max_line_bytes, max_scan_bytes,
                }).await?
            } else {
                catalog.search_episodes(store, &query, scan_limit, top, max_line_bytes).await?
            };
            print(&json!(result))?;
        }
        EpisodeCmd::Export { pg, cas, manifest } => {
            let catalog = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let mut record = catalog.open_episode(store, &manifest).await?;
            let mut output = io::stdout().lock();
            io::copy(&mut record, &mut output)?;
            output.flush()?;
        }
        EpisodeCmd::Revoke { pg, manifest, reviewer, evidence } => {
            let mut catalog = Catalog::open(&pg.spec()?).await?;
            let changed = catalog.revoke_episode(&manifest, &reviewer, &evidence).await?;
            print(&json!({"episode": manifest, "newly_revoked": changed}))?;
        }
    }
    Ok(0)
}
