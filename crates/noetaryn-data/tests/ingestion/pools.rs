// SPDX-License-Identifier: Apache-2.0
//! Training pools without the evaluator's hold-out, the reference refit,
//! tokenizer v2 fitting, token shards and withdrawal through lineage.

use std::collections::BTreeMap;
use std::io::Read;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus};
use noetaryn_data::{fit_reference, fit_tokenizer, ingest, split, stage, tokenize, FitOptions, ReferenceOptions};
use noetaryn_store::formats::tokenshard::TokenShard;
use noetaryn_store::formats::tree::load_tree;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use noetaryn_text::{write_pool, Body, Document, PoolReader};
use noetaryn_tokenizer::bpe::{Bpe, BOS};
use serde_json::{json, Value};

use crate::fixture::{approve, dialogue, fixture, leaves, manifest, plan, published_pool, reference, retained, ARTICLE};

#[tokio::test]
async fn training_pool_tokenizer_and_token_shards() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = fixture(dir.path());
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    let raw_provenance = approve(&mut db, &staged).await;
    let (reference, _) = reference(&mut db, &cas, &retained()).await;
    let unsplit: Digest = serde_json::from_value(ingest(&mut db, cas.clone(), plan(&v), reference, 1).await.unwrap()["manifest"].clone()).unwrap();
    let o = ReferenceOptions { seed: 5, per_million: 1_000_000 };
    assert!(fit_reference(&mut db, cas.clone(), unsplit, o, 1).await.is_err(), "a reference is fitted on a training pool");
    // The pool as the evaluator reads it; it holds out one document by identity.
    let mut stream = Vec::new();
    write_pool(&cas, &unsplit, &mut stream).unwrap();
    let mut docs = Vec::new();
    let counts = PoolReader::open(stream.as_slice()).unwrap().shards(|shard| {
        docs.extend(shard);
        Ok(())
    });
    let counts = counts.unwrap();
    assert_eq!((docs.len() as u64, counts.articles + counts.dialogues), (3, 3));
    let kept = |d: &Document| ["The ocean is a body of water.", "less dense than water"].iter().any(|t| d.body.text().contains(t));
    let held = docs.iter().find(|d| !kept(d)).unwrap();
    assert!(split(&mut db, cas.clone(), unsplit, "unknown/key\n".into(), None, 1).await.is_err(), "not a document of the pool");
    let train = split(&mut db, cas.clone(), unsplit, format!("{}\n", held.id()), None, 1).await.unwrap();
    assert_eq!((&train["documents"], &train["held_out_documents"]), (&json!(2), &json!(1)));
    let train: Digest = serde_json::from_value(train["manifest"].clone()).unwrap();
    assert!(split(&mut db, cas.clone(), train, String::new(), None, 1).await.is_err(), "only an unsplit pool is split");
    // The reference refits to the same manifest whatever the thread count.
    let pool = manifest(&cas, &reference).parent_digests[0];
    let refit = fit_reference(&mut db, cas.clone(), pool, o, available_jobs()).await.unwrap();
    assert_eq!((&refit["manifest"], &refit["newly_published"]), (&json!(reference), &json!(false)));

    let o = FitOptions { seed: 7, per_million: 1_000_000, vocab_size: 300 };
    assert!(fit_tokenizer(&mut db, cas.clone(), unsplit, o, 1).await.is_err(), "not a training pool");
    assert!(fit_tokenizer(&mut db, cas.clone(), train, FitOptions { per_million: 1, ..o }, 1).await.is_err(), "empty sample");
    let fitted = fit_tokenizer(&mut db, cas.clone(), train, o, 1).await.unwrap();
    assert_eq!(fitted["sampled_documents"], 2);
    let again = fit_tokenizer(&mut db, cas.clone(), train, o, available_jobs()).await.unwrap();
    assert_eq!((&again["manifest"], &again["newly_published"]), (&fitted["manifest"], &json!(false)));
    let tokenizer: Digest = serde_json::from_value(fitted["manifest"].clone()).unwrap();
    let parts = manifest(&cas, &tokenizer).object_references;
    let bpe = Bpe::load(&cas.read_small(&parts[0].sha256, 1 << 20).unwrap(), &cas.read_small(&parts[1].sha256, 1 << 20).unwrap()).unwrap();
    assert_eq!(json!(bpe.digest()), fitted["tokenizer"]);

    assert!(tokenize(&mut db, cas.clone(), unsplit, tokenizer, None, 1).await.is_err());
    let tokens = tokenize(&mut db, cas.clone(), train, tokenizer, None, available_jobs()).await.unwrap();
    assert_eq!(tokens["documents"], 2);
    assert_eq!(tokenize(&mut db, cas.clone(), train, tokenizer, None, 1).await.unwrap()["manifest"], tokens["manifest"]);
    // A pool that continues a family excludes the family's hold-out, read
    // from the pool it was drawn from, and copies of its documents.
    let (other, _) = published_pool(&mut db, &cas, &[Body::Article { text: ARTICLE.into() }, dialogue("Other?", "Other.")], "unsplit").await;
    let ids = |n: &[&str]| n.iter().map(|k| format!("{}/{k}\n", Digest::of(b"reference fixture"))).collect::<String>();
    assert!(split(&mut db, cas.clone(), unsplit, ids(&["0", "9"]), Some(other), 1).await.is_err(), "not a held-out document");
    let copied = split(&mut db, cas.clone(), unsplit, ids(&["0", "1"]), Some(other), 1).await.unwrap();
    assert_eq!((&copied["documents"], &copied["held_out_documents"], &copied["held_out_copies"]), (&json!(2), &json!(0), &json!(1)));
    let copied: Digest = serde_json::from_value(copied["manifest"].clone()).unwrap();
    let mut parents = vec![unsplit, other];
    parents.sort();
    assert_eq!(manifest(&cas, &copied).parent_digests, parents, "both pools, in canonical order");
    assert!(tokenize(&mut db, cas.clone(), copied, tokenizer, None, 1).await.is_err(), "a different hold-out");
    // The family's tokenizer encodes a pool that inherits the same identities.
    let family = split(&mut db, cas.clone(), unsplit, format!("{}\n", held.id()), Some(unsplit), 1).await.unwrap();
    assert_eq!((&family["held_out_documents"], &family["held_out_copies"]), (&json!(1), &json!(0)));
    let family: Digest = serde_json::from_value(family["manifest"].clone()).unwrap();
    assert_ne!(family, train);
    assert_eq!(tokenize(&mut db, cas.clone(), family, tokenizer, None, 1).await.unwrap()["documents"], 2);
    let root: Digest = serde_json::from_value(tokens["manifest"].clone()).unwrap();
    // Every document was placed automatically at form, tier, kind and
    // source: its source is one of the pool's reviewed raw manifests, and its
    // tier the one the decision ledger recorded when the pool admitted it.
    let (tree, shards) = load_tree(cas.as_ref(), leaves(&cas, &root)).unwrap();
    assert_eq!((tree.root().total.documents, tree.depth(), &tokens["tree"]["depth"]), (2, 4, &json!(4)));
    let sources: Vec<String> = manifest(&cas, &unsplit).attributes.into_iter().filter(|(k, _)| k.starts_with("source.")).map(|(_, v)| v).collect();
    let mut recorded: BTreeMap<String, u64> = BTreeMap::new();
    for r in leaves(&cas, &unsplit).iter().filter(|r| r.role == "decisions") {
        let mut bytes = Vec::new();
        cas.open(&r.sha256).unwrap().read_to_end(&mut bytes).unwrap();
        for row in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let row: Value = serde_json::from_slice(row).unwrap();
            let id = format!("{}/{}", row["source_sha256"].as_str().unwrap(), row["key"].as_str().unwrap());
            if row["verdict"] == "APPROVED" && id != held.id() {
                *recorded.entry(row["tier"].as_str().unwrap().to_owned()).or_default() += 1;
            }
        }
    }
    let mut placed: BTreeMap<String, u64> = BTreeMap::new();
    for node in tree.nodes().iter().filter(|n| n.own.shards > 0) {
        let names: Vec<&str> = node.path.iter().map(|f| f.name()).collect();
        assert_eq!(names, ["form", "tier", "kind", "source"]);
        assert!(sources.iter().any(|s| s == node.path[3].value()), "a source of the pool");
        *placed.entry(node.path[1].value().to_owned()).or_default() += node.own.documents;
    }
    assert_eq!(recorded, placed, "the tiers of the ledger");
    // With a certified placement, documents of its source kind take their
    // subject path below the form, and every other document is unplaced.
    let (_, _, fitted) = crate::placement::placement(&mut db, &cas, dir.path()).await;
    let placement: Digest = serde_json::from_value(fitted["manifest"].clone()).unwrap();
    let subjects = crate::placement::load(&cas, &placement);
    let by_subject = tokenize(&mut db, cas.clone(), train, tokenizer, Some(placement), 1).await.unwrap();
    let placed_root: Digest = serde_json::from_value(by_subject["manifest"].clone()).unwrap();
    let placed_manifest = manifest(&cas, &placed_root);
    let mut parents = vec![train, tokenizer, placement];
    parents.sort();
    assert_eq!((&placed_manifest.parent_digests, &placed_manifest.attributes["placement"]), (&parents, &placement.to_hex()));
    let (placed_tree, _) = load_tree(cas.as_ref(), leaves(&cas, &placed_root)).unwrap();
    for node in placed_tree.nodes().iter().filter(|n| n.own.shards > 0) {
        let names: Vec<&str> = node.path.iter().map(|f| f.name()).collect();
        let values: Vec<&str> = node.path.iter().map(|f| f.value()).collect();
        let depth = names.len() - 4;
        assert!(depth >= 1 && names[1..=depth].iter().all(|&n| n == "subject") && names[depth + 1..] == ["tier", "kind", "source"], "{names:?}");
        let want = if values[0] == "article" { subjects.place(values[depth + 2], ARTICLE).unwrap() } else { vec!["unplaced"] };
        assert_eq!(values[1..=depth], want[..], "the subject path of the placement");
    }
    let mut text = String::new();
    for r in shards {
        let bytes = cas.read_small(&r.sha256, 8 << 20).unwrap();
        let shard = TokenShard::parse(&bytes).unwrap();
        assert_eq!((shard.tokenizer, shard.vocab_size), (bpe.digest(), bpe.vocab_size()));
        for d in 0..shard.document_count {
            let doc = shard.document(d);
            assert_eq!(doc[0], BOS);
            text.push_str(&String::from_utf8(bpe.decode(&doc).unwrap()).unwrap());
        }
    }
    assert!(text.contains("The ocean is a body of water.") && text.contains("less dense than water"));
    assert!(!text.contains(held.body.texts()[0]), "the held-out document is not trained on");

    assert!(db.manifest_admitted(&root).await.unwrap());
    // Withdrawing a raw source blocks every derived dataset, even while its
    // inherited leaf provenance records remain approved.
    db.decide_rights(raw_provenance, RightsStatus::Withdrawn, "source withdrawn", "fixture").await.unwrap();
    for d in [unsplit, train, tokenizer, root] {
        assert!(!db.manifest_admitted(&d).await.unwrap());
    }
    assert!(split(&mut db, cas.clone(), unsplit, format!("{}\n", held.id()), None, 1).await.is_err());
    assert!(fit_tokenizer(&mut db, cas.clone(), train, o, 1).await.is_err());
    assert!(tokenize(&mut db, cas.clone(), train, tokenizer, None, 1).await.is_err());
    db.decide_rights(raw_provenance, RightsStatus::Approved, "source reviewed again", "fixture").await.unwrap();
    assert!(db.manifest_admitted(&root).await.unwrap());

    // Withdrawing the tokenizer's rights stops its use.
    let spec = ProvenanceRecord {
        object: parts[0].sha256,
        source_id: format!("b1/{train}/noetaryn.b1.tokenizer/1"),
        acquired_at: std::time::UNIX_EPOCH,
        rights_status: RightsStatus::Approved,
        rights_evidence: format!("Inherited B1 rights from admitted pool {train}"),
        transform_version: "noetaryn.b1.tokenizer/1".into(),
        reviewer: None,
    };
    let id = db.ensure_provenance(&spec).await.unwrap();
    db.decide_rights(id, RightsStatus::Withdrawn, "withdrawn", "fixture").await.unwrap();
    assert!(tokenize(&mut db, cas, train, tokenizer, None, 1).await.is_err());
}
