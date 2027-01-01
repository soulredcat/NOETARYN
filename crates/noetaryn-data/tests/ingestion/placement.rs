// SPDX-License-Identifier: Apache-2.0
//! The subject placer: fitted on the labeled documents of a training pool,
//! certified on others and published with its lineage, the same whatever
//! the thread count; and the placement as tokenization reads it.

use std::path::Path;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::Catalog;
use noetaryn_data::{fit_placer, label_subjects, stage, PlacerOptions};
use noetaryn_place::{Placement, PlacementPolicy, SubjectTree};
use noetaryn_random::SplitMix64;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use noetaryn_text::{Body, Document};
use serde_json::{json, Value};

use crate::fixture::{approve, blob, bz, document_pool, leaves, manifest, plan, published_pool};

/// Three subjects of subject tree 1, their root category and their words.
const SUBJECTS: [(&str, &str, [&str; 6]); 3] = [
    ("quantum_physics", "Quantum mechanics", ["quantum", "wave", "particle", "spin", "photon", "entanglement"]),
    ("organic_reactions", "Organic reactions", ["carbon", "reaction", "molecule", "bond", "ester", "alkene"]),
    ("history", "History", ["empire", "king", "war", "century", "treaty", "dynasty"]),
];
const ARTICLES: usize = 2400;

pub fn options() -> PlacerOptions {
    PlacerOptions { seed: 11, per_subject: 5000, calibration: 100_000, buckets: 1 << 12 }
}

/// An article of subject `s`: half its words are the subject's, the rest common.
pub fn article(s: usize, seed: u64) -> String {
    let common = ["the", "of", "and", "is", "in", "on", "with", "a", "was", "by"];
    let mut r = SplitMix64::new(seed);
    let mut pick = |n: usize| (r.next_u64() % n as u64) as usize;
    (0..24).map(|_| if pick(2) == 0 { SUBJECTS[s].2[pick(6)] } else { common[pick(10)] }).collect::<Vec<_>>().join(" ")
}

/// A dump with a page for every root category of subject tree 1, then
/// `ARTICLES` articles of the three subjects in turn, each in its subject's
/// root category; and the articles' page identities and texts.
fn dump(dir: &Path) -> (Value, Vec<(String, String)>) {
    let tree = SubjectTree::subjects1();
    let (mut xml, mut index, mut articles) = (String::from("<mediawiki>"), String::new(), vec![]);
    let mut page = |id: usize, ns: u32, title: &str, text: &str| {
        xml += &format!("<page><title>{title}</title><ns>{ns}</ns><id>{id}</id><revision><text>{text}</text></revision></page>");
        index += &format!("0:{id}:{title}\n");
    };
    let mut id = 100;
    for c in tree.subjects.iter().flat_map(|s| &s.categories) {
        page(id, 14, &format!("Category:{c}"), "");
        id += 1;
    }
    for n in 0..ARTICLES {
        let text = article(n % 3, n as u64);
        page(id, 0, &format!("Article {n}"), &format!("{text} [[Category:{}]]", SUBJECTS[n % 3].1));
        articles.push((id.to_string(), text));
        id += 1;
    }
    xml += "</mediawiki>";
    let plan = json!({"format_version":1, "max_records":10_000, "max_decoded_bytes":100_000_000, "sources":[
        {"kind":"wikipedia","file":blob(dir,"placed-wiki",&bz(&xml)),"index":blob(dir,"placed-index",&bz(&index)),
         "license":"CC-BY-SA-4.0 AND GFDL","attribution":"local generator"}]});
    (plan, articles)
}

/// The labels of the generated dump, a training pool of its articles and
/// the placement fitted on them with one thread.
pub async fn placement(db: &mut Catalog, cas: &Arc<LocalCas>, dir: &Path) -> (Digest, Digest, Value) {
    let (v, articles) = dump(dir);
    let staged = stage(db, cas.clone(), &plan(&v)).await.unwrap();
    approve(db, &staged).await;
    let labeled = label_subjects(db, cas.clone(), plan(&v), 1).await.unwrap();
    assert_eq!(labeled["counts"]["labeled"], ARTICLES);
    let labels: Digest = serde_json::from_value(labeled["manifest"].clone()).unwrap();
    let source_sha256 = serde_json::from_value(v["sources"][0]["file"]["sha256"].clone()).unwrap();
    let docs: Vec<Document> = articles
        .into_iter()
        .map(|(key, text)| {
            let body = Body::Article { text };
            Document { source_sha256, key, content_sha256: body.digest(), body }
        })
        .collect();
    let (pool, _) = document_pool(db, cas, &docs, "train").await;
    let fitted = fit_placer(db, cas.clone(), labels, pool, options(), 1).await.unwrap();
    (labels, pool, fitted)
}

/// The placement of a published placement manifest.
pub fn load(cas: &LocalCas, digest: &Digest) -> Placement {
    let refs = leaves(cas, digest);
    let leaf = |role: &str| cas.read_small(&refs.iter().find(|r| r.role == role).unwrap().sha256, 1 << 30).unwrap();
    Placement::new(PlacementPolicy::parse(&leaf("policy")).unwrap(), SubjectTree::parse(&leaf("subjects")).unwrap(), &leaf("placer")).unwrap()
}

#[tokio::test]
async fn the_placer_is_fitted_certified_and_published_with_its_lineage() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let (labels, pool, fitted) = placement(&mut db, &cas, dir.path()).await;
    let again = fit_placer(&mut db, cas.clone(), labels, pool, options(), available_jobs()).await.unwrap();
    assert_eq!((&again["manifest"], &again["newly_published"]), (&fitted["manifest"], &json!(false)), "the same placer whatever the threads");

    let counts = &fitted["counts"];
    let (train, calibration) = (counts["train"].as_u64().unwrap(), counts["calibration"].as_u64().unwrap());
    assert_eq!((counts["labeled"].as_u64(), train + calibration), (Some(ARTICLES as u64), ARTICLES as u64));
    assert!(calibration > 300 && counts["placed"].as_u64().unwrap() * 10 >= calibration * 9, "{counts}");
    let groups = fitted["groups"].as_array().unwrap();
    assert_eq!((groups.len(), &groups[0]["name"], &groups[0]["documents"]), (1, &json!("all"), &json!(calibration)), "no field has 1,000 calibration documents");

    let digest: Digest = serde_json::from_value(fitted["manifest"].clone()).unwrap();
    assert_eq!(manifest(&cas, &digest).parent_digests, [labels, pool]);
    let placed = load(&cas, &digest);
    assert_eq!(placed.policy.threshold_per_mille, fitted["threshold_per_mille"].as_u64().unwrap() as u32);
    assert_eq!(placed.place("wikipedia", &article(0, 99_999)).unwrap(), ["physics", "quantum_physics"]);
    assert_eq!(placed.place("wikipedia", &article(1, 99_998)).unwrap(), ["chemistry", "organic_chemistry", "organic_reactions"]);
    assert_eq!(placed.place("dolly", &article(2, 99_997)).unwrap(), ["unplaced"], "only the calibrated source kind");

    assert!(fit_placer(&mut db, cas.clone(), pool, pool, options(), 1).await.is_err(), "not a labels manifest");
    let (unlabeled, _) = published_pool(&mut db, &cas, &[Body::Article { text: article(0, 1) }], "train").await;
    assert!(fit_placer(&mut db, cas.clone(), labels, unlabeled, options(), 1).await.is_err(), "no labeled documents");
    assert!(fit_placer(&mut db, cas.clone(), labels, pool, PlacerOptions { buckets: 1000, ..options() }, 1).await.is_err());
}
