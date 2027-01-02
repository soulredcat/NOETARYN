// SPDX-License-Identifier: Apache-2.0
//! A run that extends an admitted pool: a later dataset is deduplicated
//! against every document already admitted, across sources and runs, and
//! the new pool carries the old one's documents and lineage. Without the
//! extension the same dataset would admit its copies.

use std::io::Write;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, RightsStatus};
use noetaryn_data::{ingest, stage};
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use noetaryn_text::Body;
use serde_json::{json, Value};

use crate::fixture::{approve, blob, bz, dialogue, fixture, leaves, manifest, plan, reference, retained, ARTICLE};

const RIVER: (&str, &str, &str) = ("Where is the river?", "In the valley.", "The river is in the valley.");

/// The sentence by which the later page differs from the admitted article.
const ADDED: &str = " The sea moves.";

/// A later dataset: Dolly records with an exact copy of each admitted
/// dialogue and one new record, and a page that nearly copies the article.
fn later(dir: &std::path::Path, extends: Option<Digest>) -> Value {
    let records = [
        json!({"instruction": "Where is the mountain?", "context": "On the island.", "response": "The mountain is on the island."}),
        json!({"instruction": "Why does ice float?", "context": "", "response": "It is less dense than water."}),
        json!({"instruction": RIVER.0, "context": RIVER.1, "response": RIVER.2}),
    ];
    let mut dolly = Vec::new();
    for r in records {
        writeln!(dolly, "{r}").unwrap();
    }
    let text = format!("{}{ADDED}", ARTICLE.replacen("ocean", "[[sea|ocean]]", 1));
    let stream = bz(&format!("<mediawiki><page><ns>0</ns><id>7</id><revision><text>{text}</text></revision></page></mediawiki>"));
    let mut v = json!({"format_version": 1, "max_records": 100, "max_decoded_bytes": 1000000, "sources": [
        {"kind": "dolly", "file": blob(dir, "later-dolly", &dolly), "license": "CC-BY-SA-3.0", "attribution": "generator"},
        {"kind": "wikipedia", "file": blob(dir, "later-wiki", &stream), "index": blob(dir, "later-index", &bz("0:7:Sea\n")),
         "license": "CC-BY-SA-4.0 AND GFDL", "attribution": "local generator"},
    ]});
    if let Some(pool) = extends {
        v["extends"] = json!(pool);
    }
    v
}

/// The documents of a pool and the rows of its decision ledger.
fn contents(cas: &LocalCas, pool: &Digest) -> (usize, Vec<Value>) {
    let (mut documents, mut decisions) = (0, vec![]);
    for r in leaves(cas, pool) {
        let bytes = cas.read_small(&r.sha256, 8 << 20).unwrap();
        let rows = std::str::from_utf8(&bytes).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
        match r.role.as_str() {
            "decisions" => decisions.extend(rows),
            _ => documents += rows.count(),
        }
    }
    (documents, decisions)
}

#[tokio::test]
async fn an_extension_admits_no_copy_of_what_was_admitted_before() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let river = dialogue(&format!("{}\n\n{}", RIVER.0, RIVER.1), RIVER.2);
    // The reference knows every later unit, so the engine alone would admit each.
    let near = Body::Article { text: format!("{ARTICLE}{ADDED}") };
    let bodies: Vec<Body> = retained().into_iter().chain([river, near]).collect();
    let (reference, _) = reference(&mut db, &cas, &bodies).await;

    let v = fixture(dir.path());
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    let first_rights = approve(&mut db, &staged).await;
    let first = ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.unwrap();
    assert_eq!(first["audit"]["retained"], 3);
    let pool: Digest = serde_json::from_value(first["manifest"].clone()).unwrap();
    let standalone = later(dir.path(), None);
    let staged = stage(&mut db, cas.clone(), &plan(&standalone)).await.unwrap();
    approve(&mut db, &staged).await;
    let alone = ingest(&mut db, cas.clone(), plan(&standalone), reference, 1).await.unwrap();
    assert_eq!(alone["audit"]["retained"], 4, "one run alone keeps the copies of another run's documents");

    let extension = later(dir.path(), Some(pool));
    let result = ingest(&mut db, cas.clone(), plan(&extension), reference, 1).await.unwrap();
    let audit = &result["audit"];
    assert_eq!((&audit["seen"], &audit["retained"], &result["extended_documents"]), (&json!(4), &json!(1), &json!(3)));
    assert_eq!((&audit["reasons"]["exact"], &audit["reasons"]["near"]), (&json!(2), &json!(1)), "{audit}");
    let extended: Digest = serde_json::from_value(result["manifest"].clone()).unwrap();
    let root = manifest(&cas, &extended);
    assert!(root.parent_digests.contains(&pool) && root.parent_digests.contains(&reference));
    assert_eq!((root.attributes["extends"].as_str(), root.attributes["extends.documents"].as_str()), (pool.to_hex().as_str(), "3"));
    let (documents, decisions) = contents(&cas, &extended);
    assert_eq!((documents, decisions.len()), (4, 10 + 4), "the old pool's documents and ledger are carried");
    let copied: Vec<Digest> = decisions[10..].iter().filter_map(|d| serde_json::from_value(d["duplicate_of"].clone()).ok()).collect();
    let mountain = dialogue("Where is the mountain?\n\nOn the island.", "The mountain is on the island.");
    let ice = dialogue("Why does ice float?", "It is less dense than water.");
    let article = Body::Article { text: ARTICLE.into() };
    assert_eq!(copied, [mountain.digest(), ice.digest(), article.digest()], "every planted copy names the document it repeats");
    let again = ingest(&mut db, cas.clone(), plan(&extension), reference, 2).await.unwrap();
    assert_eq!(again["manifest"], result["manifest"], "an extension is repeatable");

    let mut foreign = extension.clone();
    foreign["extends"] = json!(reference);
    assert!(ingest(&mut db, cas.clone(), plan(&foreign), reference, 1).await.is_err(), "a reference is not a pool");
    let (other, _) = crate::fixture::reference(&mut db, &cas, &retained()).await;
    assert!(ingest(&mut db, cas.clone(), plan(&extension), other, 1).await.is_err(), "a pool of another reference");
    db.decide_rights(first_rights, RightsStatus::Withdrawn, "withdrawn", "fixture").await.unwrap();
    assert!(ingest(&mut db, cas, plan(&extension), reference, 1).await.is_err(), "a pool whose source was withdrawn");
}
