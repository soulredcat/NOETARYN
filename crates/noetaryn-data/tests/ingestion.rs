// SPDX-License-Identifier: Apache-2.0
//! Native CLI and catalog checks on local, generated inputs: ingestion,
//! tokenizer v2 fitting and token shards.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use flate2::{write::GzEncoder, Compression};
use noetaryn_catalog::database::testcluster::{ClusterOptions, TestCluster};
use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_data::{fit_tokenizer, ingest, split, stage, tokenize, FitOptions, Plan};
use noetaryn_store::formats::tokenshard::TokenShard;
use noetaryn_store::manifest::walk_leaves;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestError, ObjectRef, ObjectStore};
use noetaryn_text::{write_pool, Document, PoolReader};
use noetaryn_tokenizer::bpe::{Bpe, BOS};
use serde_json::{json, Value};

fn blob(dir: &Path, name: &str, bytes: &[u8]) -> Value {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    json!({"path":path, "source_id":format!("fixture/{name}"), "sha256":Digest::of(bytes),
           "bytes":bytes.len(), "acquired_unix":1700000000})
}

fn bz(text: &str) -> Vec<u8> {
    let mut child = Command::new("/usr/bin/bzip2")
        .arg("-c")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    out.stdout
}

fn fixture(dir: &Path) -> Value {
    let text = "The [[sea|ocean]] is a body of water. The water in the sea moves with the wind and the tides. The waves carry energy from the wind and the shore is shaped by waves.";
    let page = |id, ns, text: &str| {
        format!("<page><ns>{ns}</ns><id>{id}</id><revision><text>{text}</text></revision></page>")
    };
    let first = bz(&format!("<mediawiki>{}{}", page(1, 0, text), page(2, 1, text)));
    let rest = bz(&format!(
        "{}{}</mediawiki>",
        page(3, 0, text),
        page(4, 0, &format!("{text} Next."))
    ));
    let index = bz(&format!(
        "0:1:Water\n0:2:Talk:Water\n{0}:3:Copy\n{0}:4:Near\n",
        first.len()
    ));
    let wiki = blob(dir, "wiki", &[first, rest].concat());
    let mut gzip = GzEncoder::new(vec![], Compression::fast());
    writeln!(
        gzip,
        "{}",
        json!({"prompt":{
        "role":"prompter","message_id":"q","lang":"en","text":"Why does ice float?",
        "synthetic":false,"deleted":false,"review_result":true,"replies":[
            {"role":"assistant","message_id":"a","lang":"en","text":"It is less dense than water.",
            "synthetic":false,"deleted":false,"review_result":true},
            {"role":"assistant","message_id":"b","lang":"en","text":"Excluded text.",
            "synthetic":true,"deleted":false,"review_result":true}]}})
    )
    .unwrap();
    let tree = gzip.finish().unwrap();
    let dolly = json!({"instruction":"Where is the mountain?", "context":"On the island.",
        "response":"The mountain is on the island."});
    json!({"format_version":1, "max_records":100, "max_decoded_bytes":1000000, "sources":[
        {"kind":"wikipedia","file":wiki,"index":blob(dir,"index",&index),
         "license":"CC-BY-SA-4.0 AND GFDL","attribution":"local generator"},
        {"kind":"oasst1","file":blob(dir,"one",&tree),"license":"Apache-2.0","attribution":"generator"},
        {"kind":"oasst2","file":blob(dir,"two",&tree),"license":"Apache-2.0","attribution":"generator"},
        {"kind":"dolly","file":blob(dir,"dolly",dolly.to_string().as_bytes()),
         "license":"CC-BY-SA-3.0","attribution":"generator"}
    ]})
}

fn plan(v: &Value) -> Plan {
    serde_json::from_value(v.clone()).unwrap()
}

async fn approve(db: &mut Catalog, staged: &Value) -> i64 {
    let mut first = None;
    for row in staged["records"].as_array().unwrap() {
        let id = row["provenance"].as_i64().unwrap();
        first.get_or_insert(id);
        db.decide_rights(id, RightsStatus::Approved, "local generated test only", "fixture")
            .await
            .unwrap();
    }
    first.unwrap()
}

#[tokio::test]
async fn full_pipeline_is_repeatable_and_requires_current_review() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = fixture(dir.path());

    let mut invalid = v.clone();
    invalid["sources"][0]["license"] = json!("unknown");
    assert!(stage(&mut db, cas.clone(), &plan(&invalid)).await.is_err());
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    assert_eq!(staged, stage(&mut db, cas.clone(), &plan(&v)).await.unwrap());
    assert!(ingest(&mut db, cas.clone(), plan(&v), 1).await.is_err());
    assert_eq!(db.status().await.unwrap().manifests, 0);
    let first = approve(&mut db, &staged).await;
    let mut altered = v.clone();
    altered["sources"][0]["attribution"] = json!("a different attribution");
    assert!(ingest(&mut db, cas.clone(), plan(&altered), 1).await.is_err());
    for key in ["max_decoded_bytes", "max_records"] {
        let mut small = v.clone();
        small[key] = json!(1);
        assert!(ingest(&mut db, cas.clone(), plan(&small), 1).await.is_err());
    }
    // Raw parents are durable even when normalization fails. Resume from
    // CAS with the original input file gone.
    fs::remove_file(dir.path().join("wiki")).unwrap();
    let result = ingest(&mut db, cas.clone(), plan(&v), 1).await.unwrap();
    assert_eq!(result["audit"]["seen"], 9);
    assert_eq!(result["audit"]["retained"], 3);
    assert_eq!(
        result["audit"]["excluded"],
        json!({"exact":2,"near":1,"namespace":1,"message_policy":2})
    );
    let digest = serde_json::from_value(result["manifest"].clone()).unwrap();
    let manifest = Manifest::decode_verified(&cas.read_small(&digest, 1 << 20).unwrap(), &digest).unwrap();
    assert_eq!(manifest.parent_digests.len(), 4);
    assert_eq!(manifest.attributes["split"], "unsplit");
    assert_eq!(
        manifest.parent_digests,
        db.manifest(&digest).await.unwrap().unwrap().parents
    );
    for r in manifest.object_references {
        let bytes = cas.read_small(&r.sha256, 8 << 20).unwrap();
        let contents = std::str::from_utf8(&bytes).unwrap();
        assert!(!contents.contains("Excluded text."));
        if r.role == "articles" {
            assert!(contents.contains("The ocean"));
        }
        if r.role == "dialogues" {
            assert!(contents.contains("\"role\":\"assistant\""));
        }
    }
    let before = db.status().await.unwrap();
    let again = ingest(&mut db, cas.clone(), plan(&v), available_jobs()).await.unwrap();
    assert_eq!(again["manifest"], result["manifest"]);
    assert_eq!(again["newly_published"], false);
    assert_eq!(before, db.status().await.unwrap());
    assert!(db
        .verify_references(cas.clone(), Verification::Full, 2)
        .await
        .unwrap()
        .is_clean());
    db.decide_rights(first, RightsStatus::Withdrawn, "withdrawn", "fixture")
        .await
        .unwrap();
    assert!(ingest(&mut db, cas, plan(&v), 1).await.is_err());
}

fn manifest(cas: &LocalCas, digest: &Digest) -> Manifest {
    Manifest::decode_verified(&cas.read_small(digest, 1 << 20).unwrap(), digest).unwrap()
}

/// The leaves of a manifest tree, in order.
fn leaves(cas: &LocalCas, root: &Digest) -> Vec<ObjectRef> {
    let mut out = vec![];
    let mut load = |d: &Digest| Ok::<_, ManifestError>(manifest(cas, d));
    let mut visit = |r: &ObjectRef| {
        out.push(r.clone());
        Ok::<_, ManifestError>(())
    };
    walk_leaves(&manifest(cas, root), &mut load, &mut visit).unwrap();
    out
}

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
    let unsplit: Digest = serde_json::from_value(ingest(&mut db, cas.clone(), plan(&v), 1).await.unwrap()["manifest"].clone()).unwrap();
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
    assert!(split(&mut db, cas.clone(), unsplit, "unknown/key\n".into(), 1).await.is_err(), "not a document of the pool");
    let train = split(&mut db, cas.clone(), unsplit, format!("{}\n", held.id()), 1).await.unwrap();
    assert_eq!((&train["documents"], &train["held_out_documents"]), (&json!(2), &json!(1)));
    let train: Digest = serde_json::from_value(train["manifest"].clone()).unwrap();
    assert!(split(&mut db, cas.clone(), train, String::new(), 1).await.is_err(), "only an unsplit pool is split");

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

    assert!(tokenize(&mut db, cas.clone(), unsplit, tokenizer, 1).await.is_err());
    let tokens = tokenize(&mut db, cas.clone(), train, tokenizer, available_jobs()).await.unwrap();
    assert_eq!(tokens["documents"], 2);
    assert_eq!(tokenize(&mut db, cas.clone(), train, tokenizer, 1).await.unwrap()["manifest"], tokens["manifest"]);
    let root: Digest = serde_json::from_value(tokens["manifest"].clone()).unwrap();
    let mut text = String::new();
    for r in leaves(&cas, &root) {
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
    assert!(split(&mut db, cas.clone(), unsplit, format!("{}\n", held.id()), 1).await.is_err());
    assert!(fit_tokenizer(&mut db, cas.clone(), train, o, 1).await.is_err());
    assert!(tokenize(&mut db, cas.clone(), train, tokenizer, 1).await.is_err());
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
    assert!(tokenize(&mut db, cas, train, tokenizer, 1).await.is_err());
}

#[tokio::test]
async fn refuses_replaced_files_and_corrupt_cas_input() {
    let Some(pg) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let cas = Arc::new(LocalCas::init(dir.path().join("cas"), Default::default()).unwrap());
    let mut db = Catalog::connect(&pg.spec("noetaryn")).await.unwrap();
    db.migrate().await.unwrap();
    let v = fixture(dir.path());
    let path = dir.path().join("wiki");
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(stage(&mut db, cas.clone(), &plan(&v)).await.is_err());
    bytes[0] ^= 1;
    fs::write(&path, &bytes).unwrap();
    let staged = stage(&mut db, cas.clone(), &plan(&v)).await.unwrap();
    approve(&mut db, &staged).await;
    let object = cas.object_path(&Digest::of(&bytes));
    fs::remove_file(&object).unwrap();
    fs::write(object, vec![0; bytes.len()]).unwrap();
    assert!(ingest(&mut db, cas, plan(&v), 1).await.is_err());
    assert_eq!(db.status().await.unwrap().manifests, 0);
}

#[tokio::test]
async fn cli_throughput_and_multishard_identity() {
    let options = ClusterOptions {
        durable: true,
        ..Default::default()
    };
    let Some(pg) = TestCluster::start_with(&options) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source");
    let mut writer = BufWriter::new(File::create(&path).unwrap());
    for i in 0..24_000 {
        let context = (0..28)
            .map(|j| format!("element{i}index{j}"))
            .collect::<Vec<_>>()
            .join(" ");
        writeln!(
            writer,
            "{}",
            json!({"instruction":format!("What is the first item in set {i}?"),
            "context":context,"response":format!("The first item in set {i} is element{i}index0.")})
        )
        .unwrap();
    }
    drop(writer);
    let (digest, bytes) = Digest::of_reader(&mut File::open(&path).unwrap(), 65536).unwrap();
    let input = json!({"format_version":1,"max_records":24000,"max_decoded_bytes":bytes,
        "sources":[{"kind":"dolly","attribution":"generator","license":"CC-BY-SA-3.0",
            "file":{"path":path,"bytes":bytes,"sha256":digest,"source_id":"fixture/cli","acquired_unix":1700000000}}]});
    let file = dir.path().join("plan");
    fs::write(&file, input.to_string()).unwrap();
    let mut identity = None;
    for (n, jobs) in [1, available_jobs()].into_iter().enumerate() {
        let dbname = format!("fixtures{n}");
        pg.create_database(&dbname);
        let root = dir.path().join(&dbname);
        let cas = LocalCas::init(&root, Default::default()).unwrap();
        let mut db = Catalog::connect(&pg.spec(&dbname)).await.unwrap();
        db.migrate().await.unwrap();
        let run = |action: &str, jobs: usize| -> Value {
            let out = Command::new(env!("CARGO_BIN_EXE_noetaryn-data"))
                .arg(action)
                .arg("--cas")
                .arg(&root)
                .arg("--plan")
                .arg(&file)
                .arg("--jobs")
                .arg(jobs.to_string())
                .env("NOETARYN_PG", pg.conninfo(&dbname))
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            serde_json::from_slice(&out.stdout).unwrap()
        };
        approve(&mut db, &run("stage", 1)["result"]).await;
        let report = run("ingest", jobs);
        let result = &report["result"];
        assert_eq!(result["audit"]["retained"], 24000);
        assert!(result["shards"].as_u64().unwrap() >= 2);
        let digest: Digest = serde_json::from_value(result["manifest"].clone()).unwrap();
        assert!(cas.size(&digest).unwrap().is_some());
        assert_eq!(*identity.get_or_insert(digest), digest);
        eprintln!(
            "B1 fixtures: {bytes} bytes, {jobs} workers, {} s, peak RSS {} bytes",
            report["seconds"], report["process"]["peak_rss_bytes"]
        );
    }
}
