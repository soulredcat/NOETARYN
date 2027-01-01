// SPDX-License-Identifier: Apache-2.0
//! Generated sources, their review, and admitted training pools published
//! directly, from which the admission reference of a test is fitted.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use flate2::{write::GzEncoder, Compression};
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_data::{fit_reference, Plan, ReferenceOptions};
use noetaryn_store::manifest::walk_leaves;
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestError, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::{Body, Document, Turn};
use serde_json::{json, Value};

/// The normalized text of the fixture's one retained article.
pub const ARTICLE: &str = "The ocean is a body of water. The water in the sea moves with the wind and the tides. The waves carry energy from the wind and the shore is shaped by waves.";

/// Copies of each unit in a reference pool, so that every unit has copies
/// on both sides of the reference's fitting and calibration split.
pub const COPIES: usize = 8;

/// Bytes after which a training pool starts a new shard.
const SHARD_BYTES: usize = 4 << 20;

pub fn blob(dir: &Path, name: &str, bytes: &[u8]) -> Value {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    json!({"path":path, "source_id":format!("fixture/{name}"), "sha256":Digest::of(bytes),
           "bytes":bytes.len(), "acquired_unix":1700000000})
}

pub fn bz(text: &str) -> Vec<u8> {
    let mut child = Command::new("/usr/bin/bzip2").arg("-c").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    out.stdout
}

/// A plan of four sources: pages with a talk page, an exact and a near
/// copy; one tree twice with a synthetic reply; a Dolly record and one in
/// French, which the engine refuses.
pub fn fixture(dir: &Path) -> Value {
    let text = ARTICLE.replacen("ocean", "[[sea|ocean]]", 1);
    let page = |id, ns, text: &str| format!("<page><ns>{ns}</ns><id>{id}</id><revision><text>{text}</text></revision></page>");
    let first = bz(&format!("<mediawiki>{}{}", page(1, 0, &text), page(2, 1, &text)));
    let rest = bz(&format!("{}{}</mediawiki>", page(3, 0, &text), page(4, 0, &format!("{text} Next."))));
    let index = bz(&format!("0:1:Water\n0:2:Talk:Water\n{0}:3:Copy\n{0}:4:Near\n", first.len()));
    let wiki = blob(dir, "wiki", &[first, rest].concat());
    let mut gzip = GzEncoder::new(vec![], Compression::fast());
    writeln!(gzip, "{}", json!({"prompt":{
        "role":"prompter","message_id":"q","lang":"en","text":"Why does ice float?",
        "synthetic":false,"deleted":false,"review_result":true,"replies":[
            {"role":"assistant","message_id":"a","lang":"en","text":"It is less dense than water.",
            "synthetic":false,"deleted":false,"review_result":true},
            {"role":"assistant","message_id":"b","lang":"en","text":"Excluded text.",
            "synthetic":true,"deleted":false,"review_result":true}]}}))
    .unwrap();
    let tree = gzip.finish().unwrap();
    let dolly = [
        json!({"instruction":"Where is the mountain?", "context":"On the island.", "response":"The mountain is on the island."}),
        json!({"instruction":"Quelle est la capitale de la France ?", "context":"", "response":"Paris est la capitale."}),
    ];
    let dolly = dolly.map(|d| d.to_string()).join("\n");
    json!({"format_version":1, "max_records":100, "max_decoded_bytes":1000000, "sources":[
        {"kind":"wikipedia","file":wiki,"index":blob(dir,"index",&index),
         "license":"CC-BY-SA-4.0 AND GFDL","attribution":"local generator"},
        {"kind":"oasst1","file":blob(dir,"one",&tree),"license":"Apache-2.0","attribution":"generator"},
        {"kind":"oasst2","file":blob(dir,"two",&tree),"license":"Apache-2.0","attribution":"generator"},
        {"kind":"dolly","file":blob(dir,"dolly",dolly.as_bytes()),"license":"CC-BY-SA-3.0","attribution":"generator"}
    ]})
}

pub fn plan(v: &Value) -> Plan {
    serde_json::from_value(v.clone()).unwrap()
}

pub fn dialogue(user: &str, assistant: &str) -> Body {
    let turn = |role: &str, text: &str| Turn { role: role.into(), text: text.into() };
    Body::Dialogue { turns: vec![turn("user", user), turn("assistant", assistant)] }
}

/// The bodies the fixture's sources retain.
pub fn retained() -> Vec<Body> {
    vec![
        Body::Article { text: ARTICLE.into() },
        dialogue("Why does ice float?", "It is less dense than water."),
        dialogue("Where is the mountain?\n\nOn the island.", "The mountain is on the island."),
    ]
}

pub async fn approve(db: &mut Catalog, staged: &Value) -> i64 {
    let mut first = None;
    for row in staged["records"].as_array().unwrap() {
        let id = row["provenance"].as_i64().unwrap();
        first.get_or_insert(id);
        db.decide_rights(id, RightsStatus::Approved, "local generated test only", "fixture").await.unwrap();
    }
    first.unwrap()
}

/// Publishes an admitted training pool of `bodies` and returns it with the
/// provenance of its leaves.
pub async fn training_pool(db: &mut Catalog, cas: &Arc<LocalCas>, bodies: &[Body]) -> (Digest, Vec<i64>) {
    published_pool(db, cas, bodies, "train").await
}

/// An admitted pool of `bodies` with the given split, published directly.
pub async fn published_pool(db: &mut Catalog, cas: &Arc<LocalCas>, bodies: &[Body], split: &str) -> (Digest, Vec<i64>) {
    let source_sha256 = Digest::of(b"reference fixture");
    let docs: Vec<Document> = bodies.iter().enumerate().map(|(n, body)| Document { source_sha256, key: n.to_string(), content_sha256: body.digest(), body: body.clone() }).collect();
    document_pool(db, cas, &docs, split).await
}

/// An admitted pool of `docs` with the given split, published directly.
pub async fn document_pool(db: &mut Catalog, cas: &Arc<LocalCas>, docs: &[Document], split: &str) -> (Digest, Vec<i64>) {
    let mut shards: Vec<(&str, Vec<u8>)> = vec![];
    for kind in ["articles", "dialogues"] {
        let mut shard = vec![];
        for doc in docs.iter().filter(|d| d.body.is_dialogue() == (kind == "dialogues")) {
            shard.extend(serde_json::to_vec(doc).unwrap());
            shard.push(b'\n');
            if shard.len() > SHARD_BYTES {
                shards.push((kind, std::mem::take(&mut shard)));
            }
        }
        if !shard.is_empty() {
            shards.push((kind, shard));
        }
    }
    let (mut refs, mut provenance) = (vec![], vec![]);
    for (role, bytes) in shards {
        let receipt = cas.put_bytes(&bytes).unwrap();
        db.register_object(cas.clone(), receipt.digest).await.unwrap();
        let id = db.ensure_provenance(&ProvenanceRecord {
            object: receipt.digest, source_id: format!("fixture/reference/{role}/{}", refs.len()), acquired_at: UNIX_EPOCH,
            rights_status: RightsStatus::Quarantine, rights_evidence: format!("generated reference fixture {}", receipt.digest),
            transform_version: "fixture".into(), reviewer: None,
        }).await.unwrap();
        db.decide_rights(id, RightsStatus::Approved, "local generated test only", "fixture").await.unwrap();
        refs.push(ObjectRef { role: role.into(), sha256: receipt.digest, bytes: receipt.bytes });
        provenance.push(id);
    }
    let attributes = BTreeMap::from([("encoding".to_string(), "utf8-jsonl".to_string()), ("split".into(), split.into())]);
    let encoded = Manifest::new(ManifestKind::Dataset, vec![], refs, attributes).unwrap().encode().unwrap();
    cas.put_bytes(&encoded.bytes).unwrap();
    db.publish(cas.clone(), &encoded, Verification::Full, 1).await.unwrap();
    (encoded.digest, provenance)
}

/// The admission reference fitted on a training pool of `COPIES` copies of
/// each body, and the provenance of that pool's leaves.
pub async fn reference(db: &mut Catalog, cas: &Arc<LocalCas>, bodies: &[Body]) -> (Digest, Vec<i64>) {
    let copies: Vec<_> = bodies.iter().cycle().take(bodies.len() * COPIES).cloned().collect();
    let (pool, provenance) = training_pool(db, cas, &copies).await;
    let fitted = fit_reference(db, cas.clone(), pool, ReferenceOptions { seed: 5, per_million: 1_000_000 }, 1).await.unwrap();
    (serde_json::from_value(fitted["manifest"].clone()).unwrap(), provenance)
}

pub fn manifest(cas: &LocalCas, digest: &Digest) -> Manifest {
    Manifest::decode_verified(&cas.read_small(digest, 1 << 20).unwrap(), digest).unwrap()
}

/// The leaves of a manifest tree, in order.
pub fn leaves(cas: &LocalCas, root: &Digest) -> Vec<ObjectRef> {
    let mut out = vec![];
    let mut load = |d: &Digest| Ok::<_, ManifestError>(manifest(cas, d));
    let mut visit = |r: &ObjectRef| {
        out.push(r.clone());
        Ok::<_, ManifestError>(())
    };
    walk_leaves(&manifest(cas, root), &mut load, &mut visit).unwrap();
    out
}
