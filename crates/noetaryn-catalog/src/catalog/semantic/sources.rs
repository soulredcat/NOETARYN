// SPDX-License-Identifier: Apache-2.0
//! Current source eligibility and exact source membership. A reviewed claim
//! retains access only while all of its named sources remain eligible.

use std::collections::{BTreeMap, BTreeSet};

use noetaryn_cognition::semantic::SemanticSource;
use noetaryn_store::manifest::SEGMENT_ROLE;
use tokio_postgres::GenericClient;

use crate::catalog::{parse_digest, rights::admitted_manifests};
use crate::error::CatalogError;

/// Resolve active source references and their cataloged byte lengths. The
/// distinct source roots share one traversal each for membership and rights.
pub(super) async fn active_sources(client: &impl GenericClient, sources: &[SemanticSource]) -> Result<BTreeMap<SemanticSource, u64>, CatalogError> {
    if sources.is_empty() {
        return Ok(BTreeMap::new());
    }
    let unique: BTreeSet<_> = sources.iter().copied().collect();
    let manifests: Vec<_> = unique.iter().map(|s| s.manifest.to_hex()).collect();
    let objects: Vec<_> = unique.iter().map(|s| s.object.to_hex()).collect();
    let rows = client.query(
        "WITH RECURSIVE requested(root,object) AS (
           SELECT * FROM unnest($1::text[], $2::text[])
         ), tree(root,sha) AS (
           SELECT DISTINCT r.root,r.root FROM requested r JOIN noetaryn.manifest m ON m.sha256=r.root WHERE m.kind='dataset'
           UNION
           SELECT t.root,mo.object_sha256 FROM tree t JOIN noetaryn.manifest_object mo ON mo.manifest_sha256=t.sha
             WHERE mo.role=$3
         )
         SELECT r.root,r.object,m.kind,o.logical_bytes FROM requested r
         JOIN noetaryn.manifest m ON m.sha256=r.root JOIN noetaryn.object o ON o.sha256=r.object
         WHERE (m.kind='dataset' AND EXISTS (
           SELECT 1 FROM tree t JOIN noetaryn.manifest_object mo ON mo.manifest_sha256=t.sha
             WHERE t.root=r.root AND mo.object_sha256=r.object AND mo.role<>$3
         )) OR (m.kind='episode' AND EXISTS (
           SELECT 1 FROM noetaryn.episode_access e WHERE e.manifest_sha256=r.root AND e.record_sha256=r.object AND e.active
         ))",
        &[&manifests, &objects, &SEGMENT_ROLE],
    ).await?;
    let roots: BTreeSet<String> = rows.iter().filter(|r| r.get::<_, &str>(2) == "dataset").map(|r| r.get(0)).collect();
    let admitted = admitted_manifests(client, &roots.into_iter().collect::<Vec<_>>()).await?;
    rows.into_iter().filter(|r| r.get::<_, &str>(2) == "episode" || admitted.contains(r.get::<_, &str>(0)))
        .map(|r| Ok((SemanticSource { manifest: parse_digest(r.get(0))?, object: parse_digest(r.get(1))? }, r.get::<_, i64>(3) as u64)))
        .collect()
}
