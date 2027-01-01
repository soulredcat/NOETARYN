// SPDX-License-Identifier: Apache-2.0
//! The binary end to end on a durable cluster: staging, the reference fit
//! (from a pool or a plan, not both) and ingestion of a multi-shard pool
//! give one identity whatever the thread count, with throughput reported.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::process::Command;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::{ClusterOptions, TestCluster};
use noetaryn_catalog::Catalog;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, ObjectStore};
use noetaryn_text::Body;
use serde_json::{json, Value};

use crate::fixture::{approve, dialogue, training_pool, ARTICLE, COPIES};

const RECORDS: usize = 24_000;

/// Record `i`: a question, a list of 28 numbers unique to it and an answer.
fn record(i: usize) -> (String, String, String) {
    let items: Vec<_> = (0..28).map(|j| (i * 28 + j).to_string()).collect();
    (
        format!("What is the first item in set {i}?"),
        format!("The set {i} holds the items {} and {}.", items[..27].join(", "), items[27]),
        format!("The first item in set {i} is {}.", items[0]),
    )
}

#[tokio::test]
async fn cli_throughput_and_multishard_identity() {
    let options = ClusterOptions { durable: true, ..Default::default() };
    let Some(pg) = TestCluster::start_with(&options) else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source");
    let mut writer = BufWriter::new(File::create(&path).unwrap());
    for i in 0..RECORDS {
        let (instruction, context, response) = record(i);
        writeln!(writer, "{}", json!({"instruction":instruction, "context":context, "response":response})).unwrap();
    }
    drop(writer);
    let (digest, bytes) = Digest::of_reader(&mut File::open(&path).unwrap(), 65536).unwrap();
    let input = json!({"format_version":1,"max_records":RECORDS,"max_decoded_bytes":bytes,
        "sources":[{"kind":"dolly","attribution":"generator","license":"CC-BY-SA-3.0",
            "file":{"path":path,"bytes":bytes,"sha256":digest,"source_id":"fixture/cli","acquired_unix":1700000000}}]});
    let file = dir.path().join("plan");
    fs::write(&file, input.to_string()).unwrap();
    // The reference is fitted on every eighth record and copies of the article.
    let mut bodies: Vec<Body> = (0..RECORDS).step_by(8).map(record).map(|(q, c, a)| dialogue(&format!("{q}\n\n{c}"), &a)).collect();
    bodies.extend(std::iter::repeat_n(Body::Article { text: ARTICLE.into() }, COPIES));
    let mut identity = None;
    for (n, jobs) in [1, available_jobs()].into_iter().enumerate() {
        let dbname = format!("fixtures{n}");
        pg.create_database(&dbname);
        let root = dir.path().join(&dbname);
        let cas = Arc::new(LocalCas::init(&root, Default::default()).unwrap());
        let mut db = Catalog::connect(&pg.spec(&dbname)).await.unwrap();
        db.migrate().await.unwrap();
        let run = |action: &str, args: &[&str], jobs: usize| -> Value {
            let out = Command::new(env!("CARGO_BIN_EXE_noetaryn-data"))
                .arg(action)
                .arg("--cas")
                .arg(&root)
                .args(args)
                .arg("--jobs")
                .arg(jobs.to_string())
                .env("NOETARYN_PG", pg.conninfo(&dbname))
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            serde_json::from_slice(&out.stdout).unwrap()
        };
        let plan = file.to_str().unwrap();
        approve(&mut db, &run("stage", &["--plan", plan], 1)["result"]).await;
        let (pool, _) = training_pool(&mut db, &cas, &bodies).await;
        let pool = pool.to_hex();
        let refused = |args: &[&str]| -> String {
            let out = Command::new(env!("CARGO_BIN_EXE_noetaryn-data")).arg("fit-reference").arg("--cas").arg(&root).args(args)
                .args(["--seed", "5", "--per-million", "1000000"]).env("NOETARYN_PG", pg.conninfo(&dbname)).output().unwrap();
            assert!(!out.status.success());
            String::from_utf8_lossy(&out.stderr).into_owned()
        };
        assert!(refused(&["--pool", &pool, "--plan", plan]).contains("cannot be used with"), "a pool or a plan");
        assert!(refused(&["--plan", plan]).contains("calibrate both"), "the raw sources hold no article");
        let fitted = run("fit-reference", &["--pool", &pool, "--seed", "5", "--per-million", "1000000"], jobs);
        let reference = fitted["result"]["manifest"].as_str().unwrap().to_owned();
        let report = run("ingest", &["--plan", plan, "--reference", &reference], jobs);
        let result = &report["result"];
        let retained = result["audit"]["retained"].as_u64().unwrap();
        assert_eq!(retained + result["audit"]["rejected"].as_u64().unwrap(), RECORDS as u64);
        assert!(retained as usize >= RECORDS * 95 / 100, "the policy's tails, not more: {}", result["audit"]);
        assert!(result["shards"].as_u64().unwrap() >= 2);
        let digest: Digest = serde_json::from_value(result["manifest"].clone()).unwrap();
        assert!(cas.size(&digest).unwrap().is_some());
        assert_eq!(*identity.get_or_insert((digest, reference.clone())), (digest, reference));
        eprintln!(
            "B1 fixtures: {bytes} bytes, {jobs} workers, {} s, peak RSS {} bytes, {retained} retained",
            report["seconds"], report["process"]["peak_rss_bytes"]
        );
    }
}
