// SPDX-License-Identifier: Apache-2.0
//! The first reference of a catalog, fitted on the reviewed raw sources of a
//! plan (old-issue-25). Ingestion needs a reference and a pool reference
//! needs an admitted pool, so the first one is sampled from the sources
//! themselves. They are read through ingestion's readers, with the same
//! normalization and structural refusals. A sampled unit that is an exact
//! or near duplicate of an earlier sampled unit is left out, so copies do
//! not weigh on the counts or the quantiles. The reference's parents are
//! the raw manifests, so a withdrawal of any source withdraws it too. Once
//! a pool is admitted with it and split, `fit_reference` refits the model
//! on that training pool, calibrated on admitted text alone.

use std::sync::Arc;
use std::time::UNIX_EPOCH;

use noetaryn_admission::Kind;
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_store::{LocalCas, ObjectStore};
use noetaryn_text::Index;
use serde::Serialize;
use serde_json::{json, Value};

use super::{fit, publish, Drawn, ReferenceOptions, FORMAT};
use crate::catalog::require_review;
use crate::item::Item;
use crate::source::{Plan, Result};
use crate::{dialogue, wiki};

/// What reading the sources gave the sample.
#[derive(Debug, Default, Serialize)]
struct Counts {
    /// Units the readers produced, refused ones included.
    seen: usize,
    /// Units the readers refused for their structure.
    refused: usize,
    /// Sampled units left out as copies of earlier sampled units.
    duplicates: usize,
}

fn sample(cas: &LocalCas, plan: &Plan, o: ReferenceOptions) -> Result<(Vec<Drawn>, Counts)> {
    let (mut counts, mut sampled) = (Counts::default(), Vec::new());
    let mut budget = plan.max_decoded_bytes;
    let mut index = Index::new(&cas.root().join("staging"))?;
    for source in &plan.sources {
        let source_sha256 = source.file.sha256;
        let mut push = |item: Item| -> Result<()> {
            counts.seen += 1;
            if counts.seen > plan.max_records {
                return Err("record budget exceeded".into());
            }
            let Ok((body, sig)) = item.outcome else {
                counts.refused += 1;
                return Ok(());
            };
            let id = format!("{source_sha256}/{}", item.key);
            let Some(value) = o.draws(&id) else { return Ok(()) };
            if index.insert(sig)?.is_some() {
                counts.duplicates += 1;
                return Ok(());
            }
            let kind = if body.is_dialogue() { Kind::Dialogue } else { Kind::Article };
            sampled.push(Drawn { value, id, kind, text: body.text().into_owned() });
            Ok(())
        };
        let mut input = cas.open(&source_sha256)?;
        if let Some(idx) = &source.index {
            wiki::read(&mut input, source.file.bytes, cas.open(&idx.sha256)?, &mut budget, &wiki::item, &mut push)?;
        } else {
            dialogue::read(source.kind, input, &mut budget, &mut push)?;
        }
    }
    Ok((sampled, counts))
}

/// Fits, stores and publishes the first reference model of policy `uka-2`
/// on a sample of the plan's reviewed raw sources.
pub async fn fit_bootstrap_reference(db: &mut Catalog, cas: Arc<LocalCas>, plan: Plan, o: ReferenceOptions, jobs: usize) -> Result<Value> {
    plan.validate()?;
    o.validate(jobs)?;
    require_review(db, &plan).await?;
    let mut parents = vec![];
    for source in &plan.sources {
        let raw = source.raw()?.encode()?;
        db.publish(cas.clone(), &raw, Verification::Full, jobs).await?;
        parents.push(raw.digest);
    }
    let (store, lineage) = (cas.clone(), parents.clone());
    let (plan, fitted, counts) = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        let (sampled, counts) = workers.install(|| sample(&store, &plan, o))?;
        let fitted = fit(&store, sampled, o, lineage, "raw")?;
        Ok((plan, fitted, counts))
    })
    .await??;
    require_review(db, &plan).await?;
    let acquired_at = plan.sources.iter().map(|s| s.file.time()).max().unwrap_or(UNIX_EPOCH);
    let evidence = parents.iter().map(|p| p.to_hex()).collect::<Vec<_>>().join(", ");
    for (object, role) in fitted.leaves.iter().zip(["policy", "reference"]) {
        db.register_object(cas.clone(), *object).await?;
        db.ensure_provenance(&ProvenanceRecord {
            object: *object,
            source_id: format!("b1/{}/{role}", fitted.encoded.digest),
            acquired_at,
            rights_status: RightsStatus::Approved,
            rights_evidence: format!("Inherited B1 rights from reviewed raw manifests {evidence}"),
            transform_version: FORMAT.into(),
            reviewer: None,
        })
        .await?;
        if !db.object_admitted(object).await? {
            return Err("a derived reference object has a conflicting rights decision".into());
        }
    }
    require_review(db, &plan).await?;
    let mut report = publish(db, cas, fitted, jobs).await?;
    report["parents"] = json!(parents);
    report["read"] = json!(counts);
    Ok(report)
}
