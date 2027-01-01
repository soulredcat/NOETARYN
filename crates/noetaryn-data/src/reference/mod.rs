// SPDX-License-Identifier: Apache-2.0
//! The admission engine's reference model as a catalog artifact (ADR-038).
//! It is fitted under policy `uka-2` on a seeded sample of documents and
//! published as a dataset manifest whose leaves are the canonical policy and
//! the stored model. The sample comes from an admitted training pool, the
//! manifest's parent, or, for the first reference of a catalog, from the
//! reviewed raw sources of a plan read as ingestion reads them (`raw`), whose
//! raw manifests are then its parents. A document is in the sample when its
//! draw value (the first eight bytes, little-endian, of SHA-256 of the seed
//! and its identity `source/key`) falls below the sampling rate; the same
//! value splits fitting from calibration.

mod raw;

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_admission::{Engine, Kind, Policy, Reference, Sample};
use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, EncodedManifest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::Document;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::source::Result;
use crate::tokens::catalog::{derive, require_admitted};
use crate::tokens::pool::{manifest, records, shards};

pub use raw::fit_bootstrap_reference;

pub(crate) const FORMAT: &str = "noetaryn.admission.reference/1";
const MAX_REFERENCE_BYTES: u64 = 1 << 30;

/// The sample of a reference fit.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceOptions {
    pub seed: u64,
    /// Documents sampled per million, 1..=1,000,000.
    pub per_million: u32,
}

impl ReferenceOptions {
    fn validate(&self, jobs: usize) -> Result<()> {
        if jobs == 0 || jobs > available_jobs() || self.per_million == 0 || self.per_million > 1_000_000 {
            return Err("jobs must fit the CPU allocation and per_million must be 1..=1000000".into());
        }
        Ok(())
    }

    /// Whether the document `id` is in the sample, and its draw value.
    fn draws(&self, id: &str) -> Option<u64> {
        let value = draw(self.seed, id);
        (value % 1_000_000 < u64::from(self.per_million)).then_some(value)
    }
}

pub(crate) fn draw(seed: u64, id: &str) -> u64 {
    let d = Digest::of(&[&seed.to_le_bytes()[..], id.as_bytes()].concat());
    u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// A sampled unit: its draw value, identity, kind and normalized text.
struct Drawn {
    value: u64,
    id: String,
    kind: Kind,
    text: String,
}

impl Drawn {
    fn of(value: u64, d: &Document) -> Self {
        let kind = if d.body.is_dialogue() { Kind::Dialogue } else { Kind::Article };
        Self { value, id: d.id(), kind, text: d.body.text().into_owned() }
    }
}

/// A reference fitted and stored, with its manifest not yet published.
struct Fitted {
    encoded: EncodedManifest,
    leaves: [Digest; 2],
    report: Value,
}

/// Fits policy `uka-2` on `sampled` in draw order and stores the policy, the
/// model and their manifest under `parents`; `source` names where the sample
/// came from.
fn fit(cas: &LocalCas, mut sampled: Vec<Drawn>, o: ReferenceOptions, parents: Vec<Digest>, source: &str) -> Result<Fitted> {
    sampled.sort_by(|a, b| (a.value, &a.id).cmp(&(b.value, &b.id)));
    let units: Vec<_> = sampled.iter().map(|d| Sample { kind: d.kind, text: &d.text, draw: d.value }).collect();
    let policy = Policy::uka2();
    let model = Reference::fit(&policy, &units)?;
    let calibration = model.calibration().documents;
    if calibration.contains(&0) {
        return Err("the sample must calibrate both articles and dialogues".into());
    }
    let policy_object = cas.put_bytes(&policy.canonical_bytes()?)?;
    let model_object = cas.put_bytes(&model.encode()?)?;
    let attributes = BTreeMap::from([
        ("format".to_string(), FORMAT.to_string()),
        ("policy".into(), policy.id.clone()),
        ("sample_source".into(), source.into()),
        ("sample_seed".into(), o.seed.to_string()),
        ("sample_per_million".into(), o.per_million.to_string()),
        ("sampled_documents".into(), sampled.len().to_string()),
        ("fitted_words".into(), model.tokens().to_string()),
        ("calibration_articles".into(), calibration[0].to_string()),
        ("calibration_dialogues".into(), calibration[1].to_string()),
    ]);
    let refs = vec![
        ObjectRef { role: "policy".into(), sha256: policy_object.digest, bytes: policy_object.bytes },
        ObjectRef { role: "reference".into(), sha256: model_object.digest, bytes: model_object.bytes },
    ];
    let encoded = Manifest::new(ManifestKind::Dataset, parents, refs, attributes)?.encode()?;
    cas.put_bytes(&encoded.bytes)?;
    let report = json!({
        "manifest": encoded.digest, "policy": policy.id, "policy_sha256": policy_object.digest,
        "reference_sha256": model_object.digest, "sample_source": source, "sampled_documents": sampled.len(),
        "fitted_words": model.tokens(), "calibration_documents": calibration,
    });
    Ok(Fitted { encoded, leaves: [policy_object.digest, model_object.digest], report })
}

/// Publishes a fitted reference whose leaves have their rights, and reports it.
async fn publish(db: &mut Catalog, cas: Arc<LocalCas>, fitted: Fitted, jobs: usize) -> Result<Value> {
    let receipt = db.publish(cas, &fitted.encoded, Verification::Full, jobs).await?;
    let mut report = fitted.report;
    report["newly_published"] = json!(receipt.newly_published);
    report["jobs"] = json!(jobs);
    Ok(report)
}

fn sample(cas: &LocalCas, pool: &Digest, o: ReferenceOptions) -> Result<Vec<Drawn>> {
    let parts: Vec<Result<Vec<Drawn>>> = shards(cas, pool, "train")?
        .par_iter()
        .map(|shard| Ok(records(cas, shard)?.iter().filter_map(|d| o.draws(&d.id()).map(|v| Drawn::of(v, d))).collect()))
        .collect();
    let mut sampled = Vec::new();
    for part in parts {
        sampled.extend(part?);
    }
    Ok(sampled)
}

/// Fits, stores and publishes a reference model of policy `uka-2` on a
/// sample of the admitted training pool `pool`.
pub async fn fit_reference(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, o: ReferenceOptions, jobs: usize) -> Result<Value> {
    o.validate(jobs)?;
    require_admitted(db, &[pool]).await?;
    let store = cas.clone();
    let fitted = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        let sampled = workers.install(|| sample(&store, &pool, o))?;
        fit(&store, sampled, o, vec![pool], "pool")
    })
    .await??;
    derive(db, &cas, &fitted.leaves, pool, FORMAT).await?;
    publish(db, cas, fitted, jobs).await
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
