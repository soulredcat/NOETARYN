// SPDX-License-Identifier: Apache-2.0
//! The first reference of a catalog, fitted on reviewed raw sources: it
//! needs their review, leaves out what the readers refuse and copies, has
//! one identity whatever the thread count, admits the sources' pool, and is
//! withdrawn with any of its sources.

use std::path::Path;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, RightsStatus};
use noetaryn_data::{fit_bootstrap_reference, ingest, stage, ReferenceOptions};
use noetaryn_random::SplitMix64;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

use crate::fixture::{approve, blob, bz, manifest, plan};

const ARTICLES: usize = 500;
const DIALOGUES: usize = 500;
/// Pages per compressed stream, as in the published dumps.
const STREAM: usize = 100;

const ADJECTIVES: [&str; 16] = [
    "old", "narrow", "quiet", "wide", "northern", "small", "busy", "green", "stone", "eastern", "deep", "bright", "long",
    "western", "high", "new",
];
const NOUNS: [&str; 24] = [
    "river", "valley", "forest", "city", "bridge", "harbor", "mountain", "village", "road", "lake", "school", "market",
    "castle", "island", "church", "railway", "farm", "tower", "canal", "garden", "museum", "mill", "coast", "square",
];
const VERBS: [&str; 16] = [
    "crosses", "borders", "faces", "joins", "serves", "surrounds", "follows", "reaches", "supplies", "protects", "divides",
    "overlooks", "links", "shelters", "feeds", "drains",
];

fn pick<'a>(rng: &mut SplitMix64, words: &[&'a str]) -> &'a str {
    words[(rng.next_u64() % words.len() as u64) as usize]
}

fn sentence(rng: &mut SplitMix64) -> String {
    let (adjective, subject, verb) = (pick(rng, &ADJECTIVES), pick(rng, &NOUNS), pick(rng, &VERBS));
    let (object, place) = (pick(rng, &NOUNS), pick(rng, &NOUNS));
    format!("The {adjective} {subject} {verb} the {object} of the {place}.")
}

fn sentences(rng: &mut SplitMix64, n: usize) -> String {
    (0..n).map(|_| sentence(rng)).collect::<Vec<_>>().join(" ")
}

/// A plan of a multistream dump and a Dolly file. Every tenth page is a
/// talk page, which the reader refuses, and page 7 copies page 3.
fn sources(dir: &Path) -> Value {
    let mut rng = SplitMix64::new(11);
    let mut texts: Vec<String> = (0..ARTICLES).map(|_| sentences(&mut rng, 8)).collect();
    texts[6] = texts[2].clone();
    let (mut dump, mut index) = (vec![], String::new());
    for (n, chunk) in texts.chunks(STREAM).enumerate() {
        let mut xml = if n == 0 { "<mediawiki>".to_string() } else { String::new() };
        for (k, text) in chunk.iter().enumerate() {
            let id = n * STREAM + k + 1;
            let ns = u8::from(id.is_multiple_of(10));
            xml.push_str(&format!("<page><ns>{ns}</ns><id>{id}</id><revision><text>{text}</text></revision></page>"));
            index.push_str(&format!("{}:{id}:Page {id}\n", dump.len()));
        }
        if (n + 1) * STREAM >= ARTICLES {
            xml.push_str("</mediawiki>");
        }
        dump.extend(bz(&xml));
    }
    let dolly: Vec<String> = (0..DIALOGUES)
        .map(|_| json!({"instruction": sentence(&mut rng).replacen("The ", "Which ", 1).replace('.', "?"), "context": "",
                        "response": sentences(&mut rng, 2)}).to_string())
        .collect();
    json!({"format_version":1, "max_records":ARTICLES + DIALOGUES, "max_decoded_bytes":10_000_000, "sources":[
        {"kind":"wikipedia","file":blob(dir,"wiki",&dump),"index":blob(dir,"index",&bz(&index)),
         "license":"CC-BY-SA-4.0 AND GFDL","attribution":"local generator"},
        {"kind":"dolly","file":blob(dir,"dolly",dolly.join("\n").as_bytes()),"license":"CC-BY-SA-3.0","attribution":"generator"}
    ]})
}

#[tokio::test]
async fn the_first_reference_is_fitted_on_reviewed_raw_sources() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = sources(dir.path());
    let o = ReferenceOptions { seed: 3, per_million: 1_000_000 };
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    assert!(fit_bootstrap_reference(&mut db, cas.clone(), plan(&v), o, 1).await.is_err(), "the sources need review");
    let raw = approve(&mut db, &staged).await;

    let fitted = fit_bootstrap_reference(&mut db, cas.clone(), plan(&v), o, 1).await.unwrap();
    let talk = ARTICLES / 10;
    assert_eq!(fitted["read"], json!({"seen": ARTICLES + DIALOGUES, "refused": talk, "duplicates": 1}));
    assert_eq!(fitted["sampled_documents"], json!(ARTICLES + DIALOGUES - talk - 1));
    assert_eq!(fitted["sample_source"], json!("raw"));
    let calibration: [u64; 2] = serde_json::from_value(fitted["calibration_documents"].clone()).unwrap();
    assert!(calibration.iter().all(|&n| n > 100), "both kinds calibrate: {calibration:?}");
    let reference: Digest = serde_json::from_value(fitted["manifest"].clone()).unwrap();
    let mut parents: Vec<Digest> = serde_json::from_value(fitted["parents"].clone()).unwrap();
    parents.sort();
    assert_eq!((manifest(&cas, &reference).parent_digests, parents.len()), (parents.clone(), 2), "parents in canonical order");
    let again = fit_bootstrap_reference(&mut db, cas.clone(), plan(&v), o, available_jobs()).await.unwrap();
    assert_eq!((&again["manifest"], &again["newly_published"]), (&fitted["manifest"], &json!(false)));
    let fifth = fit_bootstrap_reference(&mut db, cas.clone(), plan(&v), ReferenceOptions { per_million: 200_000, ..o }, 1).await.unwrap();
    let sampled = fifth["sampled_documents"].as_u64().unwrap();
    assert!((120..=240).contains(&sampled) && fifth["manifest"] != fitted["manifest"], "a fifth is sampled: {sampled}");

    // The reference admits the pool of its own sources, and is its parent.
    let pool = ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.unwrap();
    let audit = &pool["audit"];
    let retained = audit["retained"].as_u64().unwrap();
    assert_eq!(audit["seen"], json!(ARTICLES + DIALOGUES));
    assert!(retained as usize >= (ARTICLES + DIALOGUES - talk - 1) * 85 / 100, "the policy's tails, not more: {audit}");
    let pool: Digest = serde_json::from_value(pool["manifest"].clone()).unwrap();
    let mut lineage = [parents, vec![reference]].concat();
    lineage.sort();
    assert_eq!(manifest(&cas, &pool).parent_digests, lineage);

    // Withdrawing a source withdraws the reference and stops its use.
    db.decide_rights(raw, RightsStatus::Withdrawn, "source withdrawn", "fixture").await.unwrap();
    assert!(!db.manifest_admitted(&reference).await.unwrap());
    assert!(ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.is_err());
    assert!(fit_bootstrap_reference(&mut db, cas, plan(&v), o, 1).await.is_err());
}
