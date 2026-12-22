// SPDX-License-Identifier: Apache-2.0
//! `catalog`: migrations, status, publication, verification,
//! reconciliation, provenance, rights, legal deletion, backup and restore.

use std::fs::{self};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use noetaryn_catalog::{backup, Catalog, ConnectionSpec, ProvenanceRecord, Verification};
use noetaryn_store::ObjectStore;
use serde_json::json;

use crate::*;

/// Reads `key` from ./.env (KEY=value lines, optional quotes).
pub(crate) fn dotenv_value(key: &str) -> Res<Option<String>> {
    let path = Path::new(".env");
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
        eprintln!("noetaryn-store: warning: ./.env is readable by other users; run `chmod 600 .env`");
    }
    for line in text.lines() {
        let Some(value) = line.trim().strip_prefix(key).and_then(|r| r.strip_prefix('=')) else { continue };
        let value = value.trim();
        let unquoted = [('"', '"'), ('\'', '\'')]
            .iter()
            .find_map(|(a, b)| value.strip_prefix(*a).and_then(|v| v.strip_suffix(*b)))
            .unwrap_or(value);
        return Ok(Some(unquoted.to_owned()));
    }
    Ok(None)
}

impl PgArg {
    pub(crate) fn spec(&self) -> Res<ConnectionSpec> {
        let conninfo = match &self.pg {
            Some(s) => s.clone(),
            None => match std::env::var("NOETARYN_PG") {
                Ok(s) if !s.is_empty() => s,
                _ => dotenv_value("NOETARYN_PG")?
                    .ok_or("no catalog connection: pass --pg, set NOETARYN_PG, or put NOETARYN_PG=... in ./.env")?,
            },
        };
        Ok(ConnectionSpec::parse(&conninfo)?)
    }
}

pub(crate) fn verification(presence_only: bool) -> Verification {
    if presence_only {
        Verification::PresenceAndSize
    } else {
        Verification::Full
    }
}

pub(crate) async fn catalog_cmd(cmd: CatalogCmd) -> Res<u8> {
    match cmd {
        CatalogCmd::Migrate { pg } => {
            let spec = pg.spec()?;
            let mut c = Catalog::connect(&spec).await?;
            let r = c.migrate().await?;
            print(&json!({ "target": spec.describe(), "before": r.before, "after": r.after, "applied": r.applied }))?;
        }
        CatalogCmd::Status { pg } => {
            let spec = pg.spec()?;
            let c = Catalog::open(&spec).await?;
            print(&json!({ "target": spec.describe(), "status": c.status().await? }))?;
        }
        CatalogCmd::Publish { pg, cas, digest, presence_only, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, false)?;
            let r = c.publish_tree(store, digest, verification(presence_only), jobs.jobs).await?;
            print(&json!({ "manifest": r.manifest, "newly_published": r.newly_published, "object_count": r.object_count }))?;
        }
        CatalogCmd::Verify { pg, cas, presence_only, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let store: Arc<dyn ObjectStore> = open_cas(&cas, true)?;
            let r = c.verify_references(store, verification(presence_only), jobs.jobs).await?;
            print(&json!({ "clean": r.is_clean(), "report": r }))?;
            return Ok(if r.is_clean() { 0 } else { EXIT_INTEGRITY });
        }
        CatalogCmd::Reconcile { pg, cas, grace_secs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let r = c.reconcile(open_cas(&cas, false)?, Duration::from_secs(grace_secs)).await?;
            print(&json!(r))?;
        }
        CatalogCmd::Register { pg, cas, digest } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let bytes = c.register_object(open_cas(&cas, false)?, digest).await?;
            print(&json!({ "sha256": digest, "bytes": bytes }))?;
        }
        CatalogCmd::Provenance { pg, object, source, status, evidence, transform, reviewer, unless_recorded } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            if unless_recorded {
                if let Some(id) = c.provenance_id(&object, &source).await? {
                    print(&json!({ "provenance_id": id, "existing": true, "admitted": c.object_admitted(&object).await? }))?;
                    return Ok(0);
                }
            }
            let id = c
                .record_provenance(&ProvenanceRecord {
                    object,
                    source_id: source,
                    acquired_at: std::time::SystemTime::now(),
                    rights_status: status,
                    rights_evidence: evidence,
                    transform_version: transform,
                    reviewer,
                })
                .await?;
            print(&json!({ "provenance_id": id, "admitted": c.object_admitted(&object).await? }))?;
        }
        CatalogCmd::Admitted { pg, digest } => {
            let c = Catalog::open(&pg.spec()?).await?;
            let admitted = c.manifest_admitted(&digest).await?;
            print(&json!({"manifest": digest, "admitted": admitted}))?;
            return Ok(if admitted { 0 } else { EXIT_INTEGRITY });
        }
        CatalogCmd::Decide { pg, provenance, status, evidence, reviewer } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let id = c.decide_rights(provenance, status, &evidence, &reviewer).await?;
            print(&json!({ "decision_id": id, "provenance_id": provenance, "status": status.as_str() }))?;
        }
        CatalogCmd::Tombstone { pg, cas, reason, by, digests, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let r = c.tombstone(open_cas(&cas, false)?, &digests, &reason, &by, jobs.jobs).await?;
            print(&json!(r))?;
        }
        CatalogCmd::PropagateErasures { pg, backup: dir, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let r = backup::propagate_erasures(&mut c, &dir, jobs.jobs).await?;
            print(&json!(r))?;
        }
        CatalogCmd::Backup { pg, cas, out, jobs } => {
            let mut c = Catalog::open(&pg.spec()?).await?;
            let m = backup::backup(&mut c, open_cas(&cas, true)?, &out, jobs.jobs).await?;
            print(&json!({ "backup": out.display().to_string(), "manifest": m }))?;
        }
        CatalogCmd::Restore { pg, backup: dir, cas, jobs } => {
            let r = backup::restore(&dir, &pg.spec()?, &cas, jobs.jobs).await?;
            print(&json!(r))?;
        }
    }
    Ok(0)
}
