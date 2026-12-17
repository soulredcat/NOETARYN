// SPDX-License-Identifier: Apache-2.0
//! End-to-end operator workflow through the real binary: store files, build a
//! manifest, migrate and publish to an ephemeral catalog, detect corruption.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

use noetaryn_catalog::database::testcluster::TestCluster;
use serde_json::Value;

fn cli(cwd: &Path, pg: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_noetaryn-store"))
        .current_dir(cwd)
        .env("NOETARYN_PG", pg)
        .args(args)
        .output()
        .expect("run noetaryn-store")
}

fn json_ok(out: Output) -> Value {
    assert!(out.status.success(), "status {:?}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).expect("JSON on stdout")
}

#[test]
fn operator_workflow_publishes_and_detects_corruption() {
    let Some(cluster) = TestCluster::start() else { return };
    let pg = cluster.conninfo("noetaryn");
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path();
    let root = cwd.join("cas");
    let root_s = root.to_str().unwrap();
    for (name, body) in [("a.bin", "alpha"), ("b.bin", "bravo bravo"), ("c.bin", "charlie charlie charlie")] {
        fs::write(cwd.join(name), body).unwrap();
    }

    json_ok(cli(cwd, &pg, &["cas", "init", root_s]));
    let built = json_ok(cli(
        cwd,
        &pg,
        &["manifest", "build", "--cas", root_s, "--kind", "checkpoint", "--attr", "step=10", "w/a=a.bin", "w/b=b.bin", "w/c=c.bin"],
    ));
    assert_eq!(built["leaves"], 3);
    let digest = built["manifest"].as_str().unwrap().to_owned();

    let shown = cli(cwd, &pg, &["manifest", "show", "--cas", root_s, &digest]);
    let doc: Value = serde_json::from_slice(&shown.stdout).unwrap();
    assert_eq!(doc["attributes"]["step"], "10");

    let migrated = json_ok(cli(cwd, &pg, &["catalog", "migrate"]));
    assert_eq!(migrated["applied"], serde_json::json!([1, 2]));
    let published = json_ok(cli(cwd, &pg, &["catalog", "publish", "--cas", root_s, &digest]));
    assert_eq!(published["newly_published"], true);
    let status = json_ok(cli(cwd, &pg, &["catalog", "status"]));
    assert_eq!(status["status"]["manifests"], 1);
    assert_eq!(json_ok(cli(cwd, &pg, &["catalog", "verify", "--cas", root_s]))["clean"], true);

    // Damage one object: fsck finds it (exit 3) and quarantines it; the
    // catalog then reports the reference as missing (exit 3).
    let objects = cli(cwd, &pg, &["cas", "put", root_s, "a.bin"]);
    let line: Value = serde_json::from_slice(&objects.stdout).unwrap();
    assert_eq!(line["outcome"], "deduplicated");
    let sha = line["sha256"].as_str().unwrap();
    let path = root.join("objects/sha256").join(&sha[..2]).join(&sha[2..4]).join(sha);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&path, "alphA").unwrap();
    assert_eq!(cli(cwd, &pg, &["cas", "fsck", root_s]).status.code(), Some(3));
    let verify = cli(cwd, &pg, &["catalog", "verify", "--presence-only", "--cas", root_s]);
    assert_eq!(verify.status.code(), Some(3));
    let report: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(report["report"]["missing"], 1);

    // Remote plaintext targets are refused before any connection attempt.
    let refused = cli(cwd, "host=192.0.2.1 dbname=noetaryn", &["catalog", "status"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("refusing unencrypted connection"));
}
