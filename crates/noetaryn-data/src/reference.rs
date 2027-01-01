// SPDX-License-Identifier: Apache-2.0
//! The admission engine's reference model as a catalog artifact (ADR-038).
//! It is fitted under policy `uka-2` on a seeded sample of an admitted
//! training pool and published as a dataset manifest whose parent is that
//! pool and whose leaves are the canonical policy and the stored model. A
//! document is in the sample when its draw value (the first eight bytes,
//! little-endian, of SHA-256 of the seed and its pool identity) falls below
//! the sampling rate; the same value splits fitting from calibration.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_admission::{Engine, Kind, Policy, Reference, Sample};
use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::Document;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::source::Result;
use crate::tokens::catalog::{derive, require_admitted};
use crate::tokens::pool::{manifest, records, shards};

pub(crate) const FORMAT: &str = "noetaryn.admission.reference/1";
const MAX_REFERENCE_BYTES: u64 = 1 << 30;

/// The sample of a reference fit.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceOptions {
    pub seed: u64,
    /// Documents sampled per million, 1..=1,000,000.
    pub per_million: u32,
}

pub(crate) fn draw(seed: u64, id: &str) -> u64 {
    let d = Digest::of(&[&seed.to_le_bytes()[..], id.as_bytes()].concat());
    u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("eight bytes"))
}

fn sample(cas: &LocalCas, pool: &Digest, o: ReferenceOptions) -> Result<Vec<(u64, Document)>> {
    let parts: Vec<Result<Vec<(u64, Document)>>> = shards(cas, pool, "train")?
        .par_iter()
        .map(|shard| {
            let kept = records(cas, shard)?.into_iter().map(|d| (draw(o.seed, &d.id()), d));
            Ok(kept.filter(|(value, _)| value % 1_000_000 < u64::from(o.per_million)).collect())
        })
        .collect();
    let mut sampled = Vec::new();
    for part in parts {
        sampled.extend(part?);
    }
    sampled.sort_by_cached_key(|(value, d)| (*value, d.id()));
    Ok(sampled)
}

/// Fits, stores and publishes a reference model of policy `uka-2`.
pub async fn fit_reference(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, o: ReferenceOptions, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() || o.per_million == 0 || o.per_million > 1_000_000 {
        return Err("jobs must fit the CPU allocation and per_million must be 1..=1000000".into());
    }
    require_admitted(db, &[pool]).await?;
    let store = cas.clone();
    let (policy, model, documents) = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        let sampled = workers.install(|| sample(&store, &pool, o))?;
        let texts: Vec<_> = sampled.iter().map(|(v, d)| (d.body.is_dialogue(), d.body.text().into_owned(), *v)).collect();
        let units: Vec<_> = texts.iter().map(|(dialogue, text, draw)| Sample {
            kind: if *dialogue { Kind::Dialogue } else { Kind::Article }, text, draw: *draw,
        }).collect();
        let policy = Policy::uka2();
        let model = Reference::fit(&policy, &units)?;
        Ok((policy, model, sampled.len()))
    })
    .await??;
    let calibration = model.calibration().documents;
    if calibration.contains(&0) {
        return Err("the sample must calibrate both articles and dialogues".into());
    }
    let policy_object = cas.put_bytes(&policy.canonical_bytes()?)?;
    let model_object = cas.put_bytes(&model.encode()?)?;
    let attributes = BTreeMap::from([
        ("format".to_string(), FORMAT.to_string()),
        ("policy".into(), policy.id.clone()),
        ("sample_seed".into(), o.seed.to_string()),
        ("sample_per_million".into(), o.per_million.to_string()),
        ("sampled_documents".into(), documents.to_string()),
        ("fitted_words".into(), model.tokens().to_string()),
        ("calibration_articles".into(), calibration[0].to_string()),
        ("calibration_dialogues".into(), calibration[1].to_string()),
    ]);
    let refs = vec![
        ObjectRef { role: "policy".into(), sha256: policy_object.digest, bytes: policy_object.bytes },
        ObjectRef { role: "reference".into(), sha256: model_object.digest, bytes: model_object.bytes },
    ];
    let encoded = Manifest::new(ManifestKind::Dataset, vec![pool], refs, attributes)?.encode()?;
    cas.put_bytes(&encoded.bytes)?;
    derive(db, &cas, &[policy_object.digest, model_object.digest], pool, FORMAT).await?;
    let receipt = db.publish(cas, &encoded, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": encoded.digest, "policy": policy.id, "policy_sha256": policy_object.digest, "reference_sha256": model_object.digest,
        "sampled_documents": documents, "fitted_words": model.tokens(), "calibration_documents": calibration,
        "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}

/// The engine of an admitted reference manifest, and the policy's identity.
pub(crate) async fn load_engine(db: &Catalog, cas: &LocalCas, reference: &Digest) -> Result<(Engine, Digest)> {
    require_admitted(db, &[*reference]).await?;
    let root = manifest(cas, reference)?;
    let leaf = |role: &str| root.object_references.iter().find(|r| r.role == role).map(|r| r.sha256);
    let (Some(policy), Some(model), Some(FORMAT)) = (leaf("policy"), leaf("reference"), root.attributes.get("format").map(String::as_str)) else {
        return Err(format!("{reference} is not an admission reference manifest").into());
    };
    let policy_digest = policy;
    let policy = Policy::parse(&cas.read_small(&policy, 1 << 20)?)?;
    let model = Reference::decode(&cas.read_small(&model, MAX_REFERENCE_BYTES)?)?;
    Ok((Engine::new(policy, model)?, policy_digest))
}
