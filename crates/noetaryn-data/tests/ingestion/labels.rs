// SPDX-License-Identifier: Apache-2.0
//! Subject labels from a generated Wikipedia dump: review binding, the label
//! rule on its articles, the published lineage and thread-count determinism.

use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::Catalog;
use noetaryn_data::{label_subjects, stage};
use noetaryn_place::SubjectTree;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use serde_json::{json, Value};

use crate::fixture::{approve, blob, bz, leaves, manifest, plan};

/// A dump with a page for every root category of subject tree 1, four
/// further categories (118 category pages from ID 100), then four articles,
/// a redirect and a talk page.
fn dump(dir: &Path) -> Value {
    let tree = SubjectTree::subjects1();
    let mut pages: Vec<(u32, String, String)> = vec![];
    for c in tree.subjects.iter().flat_map(|s| &s.categories) {
        pages.push((14, format!("Category:{c}"), String::new()));
    }
    for (name, text) in [
        ("Quantum measurement", "[[Category:Quantum mechanics]]"),
        ("Physicists", "[[Category:Physics]] [[Category:People]]"),
        ("Reaction mechanisms", "[[Category:Organic reactions]]"),
        ("People", ""),
    ] {
        pages.push((14, format!("Category:{name}"), text.into()));
    }
    for (ns, title, text) in [
        (0, "Wave function collapse", "A measurement. [[Category:Quantum measurement]] [[Category:Quantum mechanics]] [[Category:Physicists]]"),
        (0, "SN2 reaction", "A reaction. [[Category:Reaction mechanisms]]"),
        (0, "History of physics", "[[Category:Physics]] [[Category:History]]"),
        (0, "Ada", "[[Category:People]] [[Category:Living people]]"),
        (0, "Old name", "#REDIRECT [[SN2 reaction]] [[Category:Chemistry]]"),
        (1, "Talk:SN2 reaction", "[[Category:Chemistry]]"),
    ] {
        pages.push((ns, title.into(), text.into()));
    }
    let (mut xml, mut index) = (String::from("<mediawiki>"), String::new());
    for (n, (ns, title, text)) in pages.iter().enumerate() {
        let id = 100 + n;
        xml += &format!("<page><title>{title}</title><ns>{ns}</ns><id>{id}</id><revision><text>{text}</text></revision></page>");
        index += &format!("0:{id}:{title}\n");
    }
    xml += "</mediawiki>";
    json!({"format_version":1, "max_records":100, "max_decoded_bytes":10_000_000, "sources":[
        {"kind":"wikipedia","file":blob(dir,"labels-wiki",&bz(&xml)),"index":blob(dir,"labels-index",&bz(&index)),
         "license":"CC-BY-SA-4.0 AND GFDL","attribution":"local generator"}]})
}

fn rows(cas: &LocalCas, root: &Digest, role: &str) -> Vec<Value> {
    let mut out = vec![];
    for r in leaves(cas, root).iter().filter(|r| r.role == role) {
        let mut bytes = Vec::new();
        cas.open(&r.sha256).unwrap().read_to_end(&mut bytes).unwrap();
        out.extend(bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()).map(|l| serde_json::from_slice::<Value>(l).unwrap()));
    }
    out
}

#[tokio::test]
async fn articles_take_the_subjects_their_category_links_give() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = dump(dir.path());
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    assert!(label_subjects(&mut db, cas.clone(), plan(&v), 1).await.is_err(), "the dump is not reviewed yet");
    approve(&mut db, &staged).await;
    let one = label_subjects(&mut db, cas.clone(), plan(&v), 1).await.unwrap();
    let all = label_subjects(&mut db, cas.clone(), plan(&v), available_jobs()).await.unwrap();
    assert_eq!(one["manifest"], all["manifest"], "the labels do not depend on the thread count");
    assert_eq!(all["newly_published"], false, "the second run publishes nothing new");
    let counts = json!({"articles":4, "labeled":2, "divided":1, "unmapped":1, "categories":119, "category_pages":118, "assigned":117, "ambiguous":0});
    assert_eq!(one["counts"], counts);

    let root: Digest = serde_json::from_value(one["manifest"].clone()).unwrap();
    let labels = manifest(&cas, &root);
    assert_eq!(labels.parent_digests, [serde_json::from_value::<Digest>(one["parent"].clone()).unwrap()]);
    assert_eq!(labels.attributes["format"], "noetaryn.subjects.labels/1");
    assert_eq!(labels.attributes["subjects.sha256"], SubjectTree::subjects1().digest().unwrap().to_hex());
    let subjects = leaves(&cas, &root).into_iter().find(|r| r.role == "subjects").unwrap();
    assert_eq!(SubjectTree::parse(&cas.read_small(&subjects.sha256, 1 << 20).unwrap()).unwrap(), SubjectTree::subjects1());
    let article = |n: usize| (100 + 118 + n).to_string();
    let want = [json!({"key":article(0), "subject":"quantum_physics"}), json!({"key":article(1), "subject":"organic_reactions"})];
    assert_eq!(rows(&cas, &root, "labels"), want, "three of three categories reach physics, two quantum physics");
    let categories = rows(&cas, &root, "categories");
    assert_eq!(categories.len(), 117);
    assert!(categories.contains(&json!({"category":"Physicists", "subject":"physics", "hops":1})));
}
