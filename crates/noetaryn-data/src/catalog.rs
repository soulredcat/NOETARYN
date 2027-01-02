// SPDX-License-Identifier: Apache-2.0
//! Bind human review to the immutable source description. Publish raw
//! parents before the derived pool and preserve withdrawals across retries.
//! A pool's parents are its raw manifests, the pool it extends if any, and
//! the admission reference that decided its documents; its attributes name
//! the policy by identity.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::manifest::walk_leaves;
use noetaryn_store::{Digest, Encoding, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use serde_json::{json, Value};

use crate::pipeline::{build, Pool, SHARD};
use crate::reference::load_engine;
use crate::source::{Blob, Plan, Result, Source};
use crate::tokens::catalog::require_admitted;
use crate::tokens::pool::manifest;

const TRANSFORM: &str = "noetaryn.b1.pool/1";

fn intake(source: &Source, b: &Blob) -> Result<ProvenanceRecord> {
    Ok(ProvenanceRecord {
        object: b.sha256,
        source_id: b.source_id.clone(),
        acquired_at: b.time(),
        rights_status: RightsStatus::Quarantine,
        rights_evidence: String::from_utf8(source.raw()?.encode()?.bytes)?,
        transform_version: TRANSFORM.into(),
        reviewer: None,
    })
}

/// Quarantine local bytes. The operator must separately record each
/// decision using the existing catalog rights command.
pub async fn stage(db: &mut Catalog, cas: Arc<LocalCas>, plan: &Plan) -> Result<Value> {
    plan.validate()?;
    let mut records = vec![];
    for source in &plan.sources {
        for (role, b) in source.blobs() {
            let (store, path) = (cas.clone(), b.path.clone());
            let metadata = std::fs::symlink_metadata(&path)?;
            if !metadata.is_file() || metadata.len() != b.bytes {
                return Err("expected a regular source file with the declared size".into());
            }
            let receipt = tokio::task::spawn_blocking(move || store.put_file(&path, Encoding::Raw)).await??;
            if receipt.digest != b.sha256 || receipt.bytes != b.bytes {
                return Err("source differs from the declared digest or size".into());
            }
            db.register_object(cas.clone(), receipt.digest).await?;
            let id = db.ensure_provenance(&intake(source, b)?).await?;
            records.push(json!({"role":role, "sha256":b.sha256, "provenance":id}));
        }
    }
    Ok(json!({"records": records, "scope":TRANSFORM}))
}

pub(crate) async fn require_review(db: &Catalog, plan: &Plan) -> Result<()> {
    for source in &plan.sources {
        for (_, b) in source.blobs() {
            if !db.reviewed(&intake(source, b)?).await? {
                return Err(format!("source {} lacks current B1 approval", b.sha256).into());
            }
        }
    }
    Ok(())
}

/// The admission lineage of a pool: policy name and identity, and the
/// reference manifest.
struct Admission {
    policy: String,
    policy_sha256: Digest,
    reference: Digest,
}

fn store_pool(cas: &LocalCas, pool: &Pool, raw: &[Digest], extends: Option<Digest>, admission: &Admission) -> Result<Digest> {
    let mut attributes = BTreeMap::from([
        ("format".into(), TRANSFORM.to_string()),
        ("encoding".into(), "utf8-jsonl".into()),
        ("split".into(), "unsplit".into()),
        ("shard_bytes".into(), SHARD.to_string()),
        ("admission.policy".into(), admission.policy.clone()),
        ("admission.policy_sha256".into(), admission.policy_sha256.to_hex()),
        ("admission.reference".into(), admission.reference.to_hex()),
        ("dedup".into(), noetaryn_text::dedup_policy()),
        ("audit".into(), serde_json::to_string(&pool.audit)?),
    ]);
    for (n, parent) in raw.iter().enumerate() {
        attributes.insert(format!("source.{n}"), parent.to_hex());
    }
    if let Some(extended) = extends {
        attributes.insert("extends".into(), extended.to_hex());
        attributes.insert("extends.documents".into(), pool.extended_documents.to_string());
    }
    let parents = raw.iter().copied().chain(extends).chain([admission.reference]).collect();
    let mut tree = SegmentedBuilder::new(ManifestKind::Dataset, parents, attributes)?;
    let mut store = |doc: EncodedManifest| -> Result<()> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for reference in pool.carried.iter().chain(pool.shards.iter().map(|(_, r)| r)) {
        tree.push(reference.clone(), &mut store)?;
    }
    let root = tree.finish(&mut store)?;
    Ok(cas.put_bytes(&root.bytes)?.digest)
}

/// Every leaf of the pool a run extends, in order, once the pool is
/// admitted, unsplit and decided under the run's own policy, reference and
/// deduplication, so that its documents and the new ones form one pool.
async fn extended(db: &Catalog, cas: &LocalCas, pool: Digest, admission: &Admission) -> Result<Vec<ObjectRef>> {
    require_admitted(db, &[pool]).await?;
    let root = manifest(cas, &pool)?;
    let expected = [
        ("format", TRANSFORM.to_string()),
        ("split", "unsplit".into()),
        ("admission.policy_sha256", admission.policy_sha256.to_hex()),
        ("admission.reference", admission.reference.to_hex()),
        ("dedup", noetaryn_text::dedup_policy()),
    ];
    if root.kind != ManifestKind::Dataset || expected.iter().any(|(k, v)| root.attributes.get(*k) != Some(v)) {
        return Err(format!("pool {pool} is not an unsplit pool of this run's policy, reference and deduplication").into());
    }
    let mut leaves = Vec::new();
    walk_leaves(&root, &mut |d: &Digest| manifest(cas, d), &mut |r: &ObjectRef| {
        leaves.push(r.clone());
        Ok(())
    })?;
    Ok(leaves)
}

/// Read only approved CAS objects and decide every unit with the engine of
/// the admitted `reference` manifest. Derivative evidence refers back to the
/// reviewed parent, never to a path or a caller-supplied approval flag.
pub async fn ingest(db: &mut Catalog, cas: Arc<LocalCas>, plan: Plan, reference: Digest, jobs: usize) -> Result<Value> {
    plan.validate()?;
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    require_review(db, &plan).await?;
    let (mut engine, policy_sha256) = load_engine(db, &cas, &reference).await?;
    let admission = Admission { policy: engine.policy().id.clone(), policy_sha256, reference };
    let extends = plan.extends;
    let carried = match extends {
        Some(pool) => extended(db, &cas, pool, &admission).await?,
        None => vec![],
    };
    let mut parents = vec![];
    for source in &plan.sources {
        let raw = source.raw()?.encode()?;
        db.publish(cas.clone(), &raw, Verification::Full, jobs).await?;
        parents.push(raw.digest);
    }
    let store = cas.clone();
    let (plan, pool) = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        let pool = workers.install(|| build(&plan, &store, &mut engine, carried))?;
        Ok((plan, pool))
    })
    .await??;
    require_review(db, &plan).await?;
    for (index, (origin, shard)) in pool.shards.iter().enumerate() {
        if index.is_multiple_of(100) {
            eprintln!("ingest: cataloging shard {} of {}", index + 1, pool.shards.len());
        }
        let raw = parents[*origin];
        db.register_object(cas.clone(), shard.sha256).await?;
        db.ensure_provenance(&ProvenanceRecord {
            object: shard.sha256,
            source_id: format!("b1/{raw}/{}", shard.role),
            acquired_at: plan.sources[*origin].file.time(),
            rights_status: RightsStatus::Approved,
            rights_evidence: format!("Inherited B1 normalization rights from reviewed raw manifest {raw}"),
            transform_version: TRANSFORM.into(),
            reviewer: None,
        })
        .await?;
        if !db.object_admitted(&shard.sha256).await? {
            return Err("derived shard has a conflicting rights decision".into());
        }
    }
    let root = store_pool(&cas, &pool, &parents, extends, &admission)?;
    require_review(db, &plan).await?;
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": root, "parents": parents, "reference": reference, "policy": admission.policy,
        "policy_sha256": policy_sha256, "newly_published": receipt.newly_published,
        "audit": pool.audit, "shards": pool.shards.len(), "jobs": jobs, "dedup_scratch_bytes": pool.dedup_scratch_bytes,
        "extends": extends, "extended_documents": pool.extended_documents,
    }))
}
