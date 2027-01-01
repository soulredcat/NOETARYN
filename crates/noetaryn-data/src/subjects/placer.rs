// SPDX-License-Identifier: Apache-2.0
//! The subject placer of a training pool. The pool's documents from the
//! labeled Wikipedia dump are drawn by seed: 80% may train the placer, at
//! most a number per subject, and the rest may calibrate it, up to a total.
//! Their texts are read in three passes (draw, train, calibrate), so memory
//! holds only the training texts. The certificate bounds the error at 1% for
//! all calibration documents and at 2% for every field with at least 1,000
//! of them, with confidence 95%. The placement is published as a dataset
//! manifest whose parents are the labels and the pool and whose leaves are
//! the policy, the stored placer and the subject tree.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::sync::Arc;

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_place::{certify, Calibrated, CertifiedGroup, Features, Group, Linear, LinearConfig, Placement, PlacementPolicy, SubjectTree, POLICY_FORMAT};
use noetaryn_store::manifest::walk_leaves;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, Encoding, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::Document;
use rayon::prelude::*;
use serde_json::{json, Value};

use super::labels::LABELS_FORMAT;
use crate::reference::draw;
use crate::source::Result;
use crate::tokens::catalog::{derive, require_admitted};
use crate::tokens::pool::{manifest, records, shards};

const TRAIN_PER_MILLE: u64 = 800;
const DELTA_PER_MILLION: u32 = 50_000;
const ALL_ALPHA_PER_MILLE: u32 = 10;
const FIELD_ALPHA_PER_MILLE: u32 = 20;
const LARGE_FIELD: u64 = 1000;
const MAX_PLACER_BYTES: u64 = 1 << 32;

/// The draw of a fit.
#[derive(Debug, Clone, Copy)]
pub struct PlacerOptions {
    pub seed: u64,
    /// Training documents per subject, at most.
    pub per_subject: usize,
    /// Calibration documents, at most.
    pub calibration: usize,
    /// Feature buckets of the placer, a power of two.
    pub buckets: u32,
}

/// A labeled document of the pool: its draw, where it is, its subject.
struct Labeled {
    draw: u64,
    shard: usize,
    record: usize,
    gold: usize,
}

/// The labels' subject tree, source file, source kind and subject by key.
fn labels_of(cas: &LocalCas, labels: &Digest) -> Result<(SubjectTree, Digest, String, HashMap<String, usize>)> {
    let root = manifest(cas, labels)?;
    let ([raw], Some(LABELS_FORMAT)) = (root.parent_digests.as_slice(), root.attributes.get("format").map(String::as_str)) else {
        return Err(format!("{labels} is not a subject labels manifest").into());
    };
    let raw = manifest(cas, raw)?;
    let file = raw.object_references.iter().find(|r| r.role == "raw").ok_or("the labels' raw manifest has no raw file")?.sha256;
    let kind = raw.attributes.get("kind").ok_or("the labels' raw manifest has no kind")?.clone();
    let (mut tree, mut rows) = (None, Vec::new());
    walk_leaves(&root, &mut |d: &Digest| manifest(cas, d), &mut |r: &ObjectRef| {
        match r.role.as_str() {
            "subjects" => tree = Some(SubjectTree::parse(&cas.read_small(&r.sha256, 1 << 24)?)?),
            "labels" => {
                cas.open(&r.sha256)?.read_to_end(&mut rows)?;
            }
            _ => {}
        }
        Ok(())
    })?;
    let tree = tree.ok_or("the labels manifest has no subject tree")?;
    let index: HashMap<&str, usize> = tree.subjects.iter().enumerate().map(|(n, s)| (s.id.as_str(), n)).collect();
    let mut gold = HashMap::new();
    for line in rows.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let row: Value = serde_json::from_slice(line)?;
        let (Some(key), Some(&n)) = (row["key"].as_str(), row["subject"].as_str().and_then(|s| index.get(s))) else {
            return Err("a label names no key or an unknown subject".into());
        };
        gold.insert(key.to_owned(), n);
    }
    Ok((tree, file, kind, gold))
}

/// `f` of the documents `wanted`, in their order, reading each shard once.
fn gather<T: Send>(cas: &LocalCas, shards: &[ObjectRef], wanted: &[Labeled], f: impl Fn(&Document) -> T + Sync) -> Result<Vec<T>> {
    let mut by_shard: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    wanted.iter().enumerate().for_each(|(i, l)| by_shard.entry(l.shard).or_default().push((i, l.record)));
    let parts: Vec<Vec<(usize, T)>> = by_shard
        .into_par_iter()
        .map(|(s, at)| -> Result<Vec<(usize, T)>> {
            let docs = records(cas, &shards[s])?;
            Ok(at.into_iter().map(|(i, r)| (i, f(&docs[r]))).collect())
        })
        .collect::<Result<_>>()?;
    let mut out: Vec<Option<T>> = (0..wanted.len()).map(|_| None).collect();
    parts.into_iter().flatten().for_each(|(i, v)| out[i] = Some(v));
    out.into_iter().map(|v| v.ok_or_else(|| "a drawn document was not found again".into())).collect()
}

struct Fitted {
    policy: PlacementPolicy,
    stored: Vec<u8>,
    tree: SubjectTree,
    counts: Value,
}

fn fit(cas: &LocalCas, labels: &Digest, pool: &Digest, o: PlacerOptions) -> Result<Fitted> {
    let (tree, source, kind, gold_of) = labels_of(cas, labels)?;
    let h = tree.hierarchy()?;
    let shards = shards(cas, pool, "train")?;
    let found: Vec<Vec<Labeled>> = shards
        .par_iter()
        .enumerate()
        .map(|(s, shard)| -> Result<Vec<Labeled>> {
            let docs = records(cas, shard)?;
            let labeled = docs.iter().enumerate().filter(|(_, d)| d.source_sha256 == source);
            Ok(labeled.filter_map(|(r, d)| gold_of.get(&d.key).map(|&gold| Labeled { draw: draw(o.seed, &d.id()), shard: s, record: r, gold })).collect())
        })
        .collect::<Result<_>>()?;
    let mut labeled: Vec<Labeled> = found.into_iter().flatten().collect();
    labeled.sort_unstable_by_key(|l| (l.draw, l.shard, l.record));
    let total = labeled.len();
    let (mut train, mut calibration, mut taken) = (vec![], vec![], HashMap::<usize, usize>::new());
    for l in labeled {
        if l.draw % 1000 < TRAIN_PER_MILLE {
            let n = taken.entry(l.gold).or_default();
            if *n < o.per_subject {
                *n += 1;
                train.push(l);
            }
        } else if calibration.len() < o.calibration {
            calibration.push(l);
        }
    }
    if train.is_empty() || calibration.is_empty() {
        return Err("the pool holds too few labeled documents to train and calibrate a placer".into());
    }
    let texts = gather(cas, &shards, &train, |d| d.body.text().into_owned())?;
    let docs: Vec<(&str, usize)> = texts.iter().zip(&train).map(|(t, l)| (t.as_str(), l.gold)).collect();
    let features = Features::Hashed { buckets: o.buckets, max_words: 512 };
    let linear = Linear::fit(&h, LinearConfig { features, ..LinearConfig::standard(o.seed) }, &docs)?;
    drop(texts);
    let paths = gather(cas, &shards, &calibration, |d| linear.config.features_of(&d.body.text()).and_then(|x| linear.descend(&x)))?.into_iter().collect::<Result<Vec<_>>>()?;
    let field = |n: usize| h.ancestors(n).last().expect("a subject has a field");
    let mut per_field: BTreeMap<usize, u64> = BTreeMap::new();
    calibration.iter().for_each(|l| *per_field.entry(field(l.gold)).or_default() += 1);
    let mut groups = vec![Group { name: "all".into(), alpha_per_mille: ALL_ALPHA_PER_MILLE }];
    let mut group_of = HashMap::new();
    for (&f, _) in per_field.iter().filter(|(_, &n)| n >= LARGE_FIELD) {
        group_of.insert(f, groups.len());
        groups.push(Group { name: format!("subject={}", tree.subjects[f].id), alpha_per_mille: FIELD_ALPHA_PER_MILLE });
    }
    let items: Vec<Calibrated> = calibration
        .iter()
        .zip(paths)
        .map(|(l, path)| Calibrated { gold: l.gold, path, groups: std::iter::once(0).chain(group_of.get(&field(l.gold)).copied()).collect() })
        .collect();
    let delta = f64::from(DELTA_PER_MILLION) / 1e6;
    let c = certify(&h, &items, &groups, delta)?.ok_or("no threshold of the placer could be certified on its calibration documents")?;
    let stored = linear.encode(&tree)?;
    let certified = groups.iter().enumerate().map(|(i, g)| CertifiedGroup { name: g.name.clone(), alpha_per_mille: g.alpha_per_mille, documents: c.documents[i], errors: c.errors[i] });
    let policy = PlacementPolicy {
        format: POLICY_FORMAT.into(), subjects: tree.id.clone(), subjects_sha256: tree.digest()?, placer_sha256: Digest::of(&stored),
        config: linear.config.clone(), kind, threshold_per_mille: c.threshold_per_mille, delta_per_million: DELTA_PER_MILLION,
        groups: certified.collect(), placed: c.placed,
    };
    let counts = json!({"labeled": total, "train": train.len(), "calibration": calibration.len(), "placed": c.placed});
    Ok(Fitted { policy, stored, tree, counts })
}

/// Fits, certifies and publishes the subject placer of a training pool from
/// a labels manifest (`label-subjects`). The result does not depend on `jobs`.
pub async fn fit_placer(db: &mut Catalog, cas: Arc<LocalCas>, labels: Digest, pool: Digest, o: PlacerOptions, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() || o.per_subject == 0 || o.calibration == 0 {
        return Err("jobs must fit the CPU allocation, and per_subject and calibration must be positive".into());
    }
    require_admitted(db, &[labels, pool]).await?;
    let store = cas.clone();
    let fitted = tokio::task::spawn_blocking(move || -> Result<_> {
        rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?.install(|| fit(&store, &labels, &pool, o))
    })
    .await??;
    let policy = cas.put_bytes(&fitted.policy.canonical_bytes()?)?;
    let placer = cas.put_encoded(&mut &fitted.stored[..], Encoding::Zstd)?;
    let subjects = cas.put_bytes(&fitted.tree.canonical_bytes()?)?;
    if placer.digest != fitted.policy.placer_sha256 {
        return Err("the stored placer differs from the one its policy names".into());
    }
    let refs = [("policy", policy.digest, policy.bytes), ("placer", placer.digest, placer.bytes), ("subjects", subjects.digest, subjects.bytes)];
    let refs: Vec<ObjectRef> = refs.into_iter().map(|(role, sha256, bytes)| ObjectRef { role: role.into(), sha256, bytes }).collect();
    let p = &fitted.policy;
    let attributes = BTreeMap::from([
        ("format".to_string(), POLICY_FORMAT.to_string()),
        ("subjects".into(), p.subjects.clone()),
        ("kind".into(), p.kind.clone()),
        ("threshold_per_mille".into(), p.threshold_per_mille.to_string()),
        ("counts".into(), fitted.counts.to_string()),
    ]);
    let encoded = Manifest::new(ManifestKind::Dataset, vec![labels, pool], refs.clone(), attributes)?.encode()?;
    cas.put_bytes(&encoded.bytes)?;
    derive(db, &cas, &refs.iter().map(|r| r.sha256).collect::<Vec<_>>(), pool, POLICY_FORMAT).await?;
    require_admitted(db, &[labels]).await?;
    let receipt = db.publish(cas, &encoded, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": encoded.digest, "policy_sha256": policy.digest, "placer_sha256": placer.digest, "threshold_per_mille": p.threshold_per_mille,
        "groups": serde_json::to_value(&p.groups)?, "counts": fitted.counts, "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}

/// The placement of a published placement manifest.
pub(crate) fn load_placement(cas: &LocalCas, digest: &Digest) -> Result<Placement> {
    let root = manifest(cas, digest)?;
    if root.attributes.get("format").map(String::as_str) != Some(POLICY_FORMAT) {
        return Err(format!("{digest} is not a placement manifest").into());
    }
    let leaf = |role: &str| root.object_references.iter().find(|r| r.role == role).map(|r| r.sha256).ok_or(format!("the placement has no {role}"));
    let policy = PlacementPolicy::parse(&cas.read_small(&leaf("policy")?, 1 << 20)?)?;
    let tree = SubjectTree::parse(&cas.read_small(&leaf("subjects")?, 1 << 24)?)?;
    Placement::new(policy, tree, &cas.read_small(&leaf("placer")?, MAX_PLACER_BYTES)?)
}
