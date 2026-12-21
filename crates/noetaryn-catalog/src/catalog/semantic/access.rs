// SPDX-License-Identifier: Apache-2.0
//! Semantic retrieval and historical inspection with current access checks.

use std::collections::BTreeSet;
use std::sync::Arc;

use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::{SemanticRecord, SemanticSource, MAX_SEMANTIC_RECORD_BYTES, SEMANTIC_COMPONENT};
use noetaryn_store::{Digest, ObjectStore};
use tokio_postgres::{GenericClient, IsolationLevel, Row};

use crate::catalog::{Catalog, parse_digest};
use crate::error::CatalogError;

use super::sources::active_sources;
use super::types::{SemanticAssociation, SemanticAssociations, SemanticInfo, SemanticPathNode, SemanticRelated, SemanticScanEntry, semantic_error, to_millis};

const SELECT_INFO: &str = "SELECT c.manifest_sha256,c.record_sha256,c.subject_sha256,c.relation_sha256,c.object_sha256,c.scope_sha256,
    c.observed_at,c.valid_from_unix_ms,c.valid_until_unix_ms,c.retain_until,c.supersedes,c.superseded_by,c.review_status,c.reviewer,
    c.revoked_at IS NOT NULL,c.retained,c.source_count,
    ARRAY(SELECT s.source_manifest_sha256 FROM noetaryn.semantic_source s WHERE s.claim_sha256=c.manifest_sha256
        ORDER BY s.source_manifest_sha256 COLLATE \"C\",s.source_object_sha256 COLLATE \"C\"),
    ARRAY(SELECT s.source_object_sha256 FROM noetaryn.semantic_source s WHERE s.claim_sha256=c.manifest_sha256
        ORDER BY s.source_manifest_sha256 COLLATE \"C\",s.source_object_sha256 COLLATE \"C\")
    FROM noetaryn.semantic_claim_access c";

fn info(row: Row) -> Result<SemanticInfo, CatalogError> {
    let digest = |i: usize| parse_digest(row.get(i));
    let optional_digest = |i: usize| row.get::<_, Option<&str>>(i).map(parse_digest).transpose();
    let manifests: Vec<String> = row.get(17);
    let objects: Vec<String> = row.get(18);
    let count = row.get::<_, i32>(16) as usize;
    if count != manifests.len() || count != objects.len() {
        return Err(semantic_error("claim source lineage is incomplete"));
    }
    let sources = manifests.iter().zip(&objects).map(|(m, o)| Ok(SemanticSource {
        manifest: parse_digest(m)?, object: parse_digest(o)?,
    })).collect::<Result<Vec<_>, CatalogError>>()?;
    let superseded_by = optional_digest(11)?;
    let retained: bool = row.get(15);
    Ok(SemanticInfo { manifest: digest(0)?, record: digest(1)?, subject: digest(2)?, relation: digest(3)?, object: digest(4)?, scope: digest(5)?,
        sources, observed_unix_ms: to_millis(row.get(6))?, valid_from_unix_ms: row.get::<_, Option<i64>>(7).map(|v| v as u64),
        valid_until_unix_ms: row.get::<_, Option<i64>>(8).map(|v| v as u64), retain_until_unix_ms: to_millis(row.get(9))?,
        supersedes: optional_digest(10)?, superseded_by, review_status: row.get::<_, &str>(12).parse()?, reviewer: row.get(13),
        revoked: row.get(14), retained, sources_active: false, readable: retained, active: retained && superseded_by.is_none() })
}

async fn infos(client: &impl GenericClient, rows: Vec<Row>) -> Result<Vec<SemanticInfo>, CatalogError> {
    let mut entries = rows.into_iter().map(info).collect::<Result<Vec<_>, _>>()?;
    let sources: Vec<_> = entries.iter().flat_map(|e| e.sources.iter().copied()).collect();
    let active = active_sources(client, &sources).await?;
    for e in &mut entries {
        e.sources_active = e.sources.iter().all(|s| active.contains_key(s));
        e.readable &= e.sources_active;
        e.active &= e.sources_active;
    }
    Ok(entries)
}

fn retrieval_concept(message: CognitiveMessage<'_>, scan_limit: u32) -> Result<Digest, CatalogError> {
    let Representation::Concept { identity } = message.route(SEMANTIC_COMPONENT)? else {
        return Err(semantic_error("semantic retrieval requires a concept identity"));
    };
    if !(1..=1_000).contains(&scan_limit) {
        return Err(semantic_error("semantic scan limit must be in 1..=1000"));
    }
    Ok(identity)
}

impl Catalog {
    /// Return the immutable identities and current review/retention metadata
    /// of a claim. The observation and context text stay in CAS.
    pub async fn semantic_info(&mut self, manifest: &Digest) -> Result<SemanticInfo, CatalogError> {
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let rows = tx.query(&format!("{SELECT_INFO} WHERE c.manifest_sha256=$1"), &[&manifest.to_hex()]).await?;
        let result = infos(&tx, rows).await?.pop().ok_or_else(|| semantic_error("unknown reviewed claim"))?;
        tx.commit().await?;
        Ok(result)
    }

    /// Bounded, digest-ordered audit metadata, including expired, withdrawn
    /// and superseded claims. Each page uses one current read snapshot.
    pub async fn semantic_inventory(&mut self, after: Option<Digest>, limit: u32) -> Result<Vec<SemanticInfo>, CatalogError> {
        if !(1..=10_000).contains(&limit) {
            return Err(semantic_error("semantic inventory limit must be in 1..=10000"));
        }
        let after = after.map(|digest| digest.to_hex());
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let rows = tx.query(&format!("{SELECT_INFO} WHERE ($1::text IS NULL OR c.manifest_sha256 COLLATE \"C\" > $1::text COLLATE \"C\")
            ORDER BY c.manifest_sha256 COLLATE \"C\" LIMIT $2"), &[&after, &i64::from(limit)]).await?;
        let entries = infos(&tx, rows).await?;
        tx.commit().await?;
        Ok(entries)
    }

    /// One-hop associative retrieval along explicitly reviewed relationships.
    /// Scans a bounded, digest-ordered set incident to an exact concept identity;
    /// conflicting statements stay distinct. No new statement is inferred.
    pub async fn related_semantic(&mut self, message: CognitiveMessage<'_>, scan_limit: u32) -> Result<SemanticRelated, CatalogError> {
        let concept = retrieval_concept(message, scan_limit)?;
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let mut rows = tx.query(&format!("{SELECT_INFO} WHERE (c.subject_sha256=$1 OR c.object_sha256=$1)
            AND c.retained AND c.superseded_by IS NULL ORDER BY c.manifest_sha256 COLLATE \"C\" LIMIT $2"),
            &[&concept.to_hex(), &(i64::from(scan_limit) + 1)]).await?;
        let scan_limit_reached = rows.len() > scan_limit as usize;
        rows.truncate(scan_limit as usize);
        let scanned = rows.len();
        let entries = infos(&tx, rows).await?;
        let attempts = entries.iter().map(|entry| SemanticScanEntry {
            manifest: entry.manifest, record: entry.record, depth: 1, active: entry.active,
        }).collect();
        let claims: Vec<_> = entries.into_iter().filter(|entry| entry.active).collect();
        tx.commit().await?;
        Ok(SemanticRelated { concept, scan_limit, scan_limit_reached, scanned,
            inactive_sources: scanned - claims.len(), attempts, claims })
    }

    /// Breadth-first associative traversal along explicitly reviewed edges.
    /// Each claim is examined at most once, including inaccessible sources.
    /// Discovery paths are bounded and tied to exact claim identities; this
    /// traversal grants no authority to derive or publish new statements.
    pub async fn associate_semantic(&mut self, message: CognitiveMessage<'_>, depth_limit: u32,
                                     scan_limit: u32) -> Result<SemanticAssociations, CatalogError> {
        let concept = retrieval_concept(message, scan_limit)?;
        if !(1..=8).contains(&depth_limit) {
            return Err(semantic_error("semantic association depth must be in 1..=8"));
        }
        let tx = self.client.build_transaction().isolation_level(IsolationLevel::RepeatableRead).read_only(true).start().await?;
        let mut frontier = BTreeSet::from([concept]);
        let mut visited = BTreeSet::from([concept]);
        let mut examined = BTreeSet::new();
        let mut nodes = vec![SemanticPathNode { concept, depth: 0, from_concept: None, via_claim: None }];
        let mut associations = Vec::new();
        let mut attempts = Vec::new();
        let mut depth_budget_exhausted = false;
        for depth in 1..=depth_limit {
            let remaining = scan_limit as usize - examined.len();
            if remaining == 0 || frontier.is_empty() {
                break;
            }
            let roots: Vec<_> = frontier.iter().map(Digest::to_hex).collect();
            let previous: Vec<_> = examined.iter().map(Digest::to_hex).collect();
            let rows = tx.query(&format!("{SELECT_INFO} WHERE (c.subject_sha256=ANY($1::text[]) OR c.object_sha256=ANY($1::text[]))
                AND NOT (c.manifest_sha256=ANY($2::text[])) AND c.retained AND c.superseded_by IS NULL
                ORDER BY c.manifest_sha256 COLLATE \"C\" LIMIT $3"), &[&roots, &previous, &(remaining as i64)]).await?;
            let mut next = BTreeSet::new();
            for claim in infos(&tx, rows).await? {
                examined.insert(claim.manifest);
                attempts.push(SemanticScanEntry { manifest: claim.manifest, record: claim.record, depth, active: claim.active });
                if !claim.active {
                    continue;
                }
                let (from, to) = match (frontier.contains(&claim.subject), frontier.contains(&claim.object)) {
                    (true, true) => (claim.subject.min(claim.object), claim.subject.max(claim.object)),
                    (true, false) => (claim.subject, claim.object),
                    (false, true) => (claim.object, claim.subject),
                    (false, false) => return Err(semantic_error("unrelated claim returned from association traversal")),
                };
                if visited.insert(to) {
                    next.insert(to);
                    nodes.push(SemanticPathNode { concept: to, depth, from_concept: Some(from), via_claim: Some(claim.manifest) });
                }
                associations.push(SemanticAssociation { depth, from_concept: from, claim });
            }
            depth_budget_exhausted = depth == depth_limit && !next.is_empty();
            frontier = next;
        }
        tx.commit().await?;
        let scanned = examined.len();
        Ok(SemanticAssociations { concept, depth_limit, scan_limit, depth_budget_exhausted,
            scan_budget_exhausted: scanned == scan_limit as usize, scanned,
            inactive_sources: scanned - associations.len(), attempts, nodes, associations })
    }

    /// Explicit operator read of a canonical observation, including readable
    /// historical versions. Recheck access after verifying the record bytes.
    pub async fn read_semantic(&mut self, cas: Arc<dyn ObjectStore>, manifest: &Digest) -> Result<Vec<u8>, CatalogError> {
        let entry = self.semantic_info(manifest).await?;
        if !entry.readable {
            return Err(semantic_error("claim or a named source is expired, withdrawn or inaccessible"));
        }
        let digest = entry.record;
        let bytes = tokio::task::spawn_blocking(move || cas.read_small(&digest, MAX_SEMANTIC_RECORD_BYTES)).await??;
        let record = SemanticRecord::decode_verified(&bytes, digest)?;
        let ids = record.identities()?;
        if (ids.subject, ids.relation, ids.object, ids.scope) != (entry.subject, entry.relation, entry.object, entry.scope) ||
            record.sources != entry.sources || record.supersedes != entry.supersedes || record.observed_unix_ms != entry.observed_unix_ms ||
            record.valid_from_unix_ms != entry.valid_from_unix_ms || record.valid_until_unix_ms != entry.valid_until_unix_ms {
            return Err(semantic_error("record differs from its cataloged semantic identity or lineage"));
        }
        if !self.semantic_info(manifest).await?.readable {
            return Err(semantic_error("claim or source access ended during verification"));
        }
        Ok(bytes)
    }

    /// Permanently withdraw access to the retained statement. Historical
    /// references remain immutable; a repeated withdrawal is idempotent.
    pub async fn revoke_semantic(&mut self, manifest: &Digest, reviewer: &str, evidence: &str) -> Result<bool, CatalogError> {
        if reviewer.trim().is_empty() || evidence.trim().is_empty() {
            return Err(semantic_error("revocation requires a reviewer and evidence"));
        }
        Ok(self.client.execute("INSERT INTO noetaryn.semantic_revocation(manifest_sha256,reviewer,evidence)
            VALUES ($1,$2,$3) ON CONFLICT (manifest_sha256) DO NOTHING", &[&manifest.to_hex(),&reviewer,&evidence]).await? == 1)
    }
}
