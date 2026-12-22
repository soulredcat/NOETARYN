// SPDX-License-Identifier: Apache-2.0
//! End-to-end operator workflow through the real binary: store files, build a
//! manifest, migrate and publish to an ephemeral catalog, detect corruption.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_store::Digest;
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
    assert_eq!(migrated["applied"], serde_json::json!([1, 2, 3, 4, 5, 6, 7]));
    let published = json_ok(cli(cwd, &pg, &["catalog", "publish", "--cas", root_s, &digest]));
    assert_eq!(published["newly_published"], true);
    let status = json_ok(cli(cwd, &pg, &["catalog", "status"]));
    assert_eq!(status["status"]["manifests"], 1);
    assert_eq!(json_ok(cli(cwd, &pg, &["catalog", "verify", "--cas", root_s]))["clean"], true);

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let record = [serde_json::json!({"format":"noetaryn.chat-record","format_version":1,"created_unix_ms":now-10,
        "checkpoint_sha256":Digest::of(b"alpha"),"step":10,"tokenizer":Digest::of(b"fixture tokenizer"),
        "context_tokens":1024,"sampling":{"temperature":0.0,"top_p":1.0,"seed":1},"limits":{"max_new":10,"max_seconds":5.0}}),
        serde_json::json!({"role":"user","text":"generated question","recorded_unix_ms":now-9}),
        serde_json::json!({"role":"assistant","text":"generated reply","recorded_unix_ms":now-8,"tokens":2,"stop":"end_of_turn","seconds":0.2})];
    let text: String = record.iter().map(|v| serde_json::to_string(v).unwrap() + "\n").collect();
    fs::write(cwd.join("conversation.jsonl"), &text).unwrap();
    let deadline = (now + 60000).to_string();
    let admitted = json_ok(cli(cwd, &pg, &["episode", "import", "--cas", root_s, "--record", "conversation.jsonl",
        "--checkpoint-manifest", &digest, "--reviewer", "fixture owner", "--approval-evidence", "generated fixture reviewed",
        "--retain-until-unix-ms", &deadline]));
    let episode = admitted["episode"]["manifest"].as_str().unwrap();
    assert_eq!(admitted["episode"]["active"], true);
    assert_eq!(json_ok(cli(cwd, &pg, &["episode", "list"]))[0]["manifest"], episode);
    let search = json_ok(cli(cwd, &pg, &["episode", "search", "--cas", root_s, "--query", "question"]));
    assert_eq!(search["hits"][0]["episode"], episode);
    assert_eq!(search["scanned_bytes"], text.len());
    assert_eq!(search["attempts"][0]["record"], admitted["episode"]["record"]);
    let too_small = json_ok(cli(cwd, &pg, &["episode", "search", "--cas", root_s, "--query", "question", "--max-scan-bytes", "1"]));
    assert_eq!(too_small["byte_limit_reached"], true);
    assert_eq!(too_small["scanned_bytes"], 0);
    assert_eq!(too_small["hits"], serde_json::json!([]));
    let exported = cli(cwd, &pg, &["episode", "export", "--cas", root_s, episode]);
    assert!(exported.status.success());
    assert_eq!(exported.stdout, text.as_bytes());

    let claim = serde_json::json!({"format":"noetaryn.semantic-record","format_version":1,
        "subject":"fixture concept","relation":"fixture relationship","object":"fixture answer","context":"generated episode",
        "observed_unix_ms":now-1,"valid_from_unix_ms":null,"valid_until_unix_ms":null,
        "sources":[{"manifest":episode,"object":admitted["episode"]["record"]}],"supersedes":null});
    fs::write(cwd.join("claim.json"), serde_json::to_vec_pretty(&claim).unwrap()).unwrap();
    let reviewed = json_ok(cli(cwd, &pg, &["semantic", "import", "--cas", root_s, "--record", "claim.json",
        "--review-status", "uncertain", "--reviewer", "fixture owner", "--review-evidence", "explicit fixture review",
        "--retain-until-unix-ms", &deadline]));
    let semantic = reviewed["claim"]["manifest"].as_str().unwrap();
    assert_eq!(reviewed["claim"]["active"], true);
    let related = json_ok(cli(cwd, &pg, &["semantic", "related", "--concept", "fixture concept"]));
    assert_eq!(related["claims"][0]["manifest"], semantic);
    assert_eq!(related["attempts"][0]["manifest"], semantic);
    assert_eq!(related["attempts"][0]["active"], true);
    let inventory = json_ok(cli(cwd, &pg, &["semantic", "list"]));
    assert_eq!(inventory[0]["manifest"], semantic);
    assert_eq!(inventory[0]["retained"], true);
    assert_eq!(json_ok(cli(cwd, &pg, &["semantic", "list", "--after", semantic])), serde_json::json!([]));
    let associated = json_ok(cli(cwd, &pg, &["semantic", "associate", "--concept", "fixture concept", "--depth-limit", "2"]));
    assert_eq!(associated["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(associated["nodes"][1]["via_claim"], semantic);
    assert_eq!(associated["associations"][0]["claim"]["manifest"], semantic);
    assert_eq!(json_ok(cli(cwd, &pg, &["semantic", "export", "--cas", root_s, semantic])), claim);

    let procedure = serde_json::json!({"format":"noetaryn.procedure-record","format_version":1,
        "task":"fixture task","skill":"fixture skill","applicability":"generated inputs only",
        "steps":["Read the fixture input", "Return the reviewed outcome"],"expected_result":"fixture outcome", "observed_unix_ms":now-1,
        "sources":[{"manifest":episode,"object":admitted["episode"]["record"]}],"supersedes":null});
    fs::write(cwd.join("procedure.json"), serde_json::to_vec_pretty(&procedure).unwrap()).unwrap();
    let reviewed_procedure = json_ok(cli(cwd, &pg, &["procedure", "import", "--cas", root_s, "--record", "procedure.json",
        "--review-status", "supported", "--reviewer", "fixture owner", "--review-evidence", "explicit fixture review",
        "--retain-until-unix-ms", &deadline]));
    let procedure_id = reviewed_procedure["procedure"]["manifest"].as_str().unwrap();
    assert_eq!(reviewed_procedure["procedure"]["step_count"], 2);
    let lookup = json_ok(cli(cwd, &pg, &["procedure", "lookup", "--task", "fixture task"]));
    assert_eq!(lookup["procedures"][0]["manifest"], procedure_id);
    assert_eq!(lookup["attempts"][0]["active"], true);
    assert_eq!(json_ok(cli(cwd, &pg, &["procedure", "list"]))[0]["manifest"], procedure_id);
    assert_eq!(json_ok(cli(cwd, &pg, &["procedure", "export", "--cas", root_s, procedure_id])), procedure);

    assert_eq!(json_ok(cli(cwd, &pg, &["episode", "revoke", episode, "--reviewer", "fixture owner", "--evidence", "fixture withdrawal"]))["newly_revoked"], true);
    assert_eq!(json_ok(cli(cwd, &pg, &["episode", "info", episode]))["active"], false);
    assert!(!cli(cwd, &pg, &["episode", "export", "--cas", root_s, episode]).status.success());
    assert_eq!(json_ok(cli(cwd, &pg, &["episode", "search", "--cas", root_s, "--query", "question"]))["hits"], serde_json::json!([]));
    assert_eq!(json_ok(cli(cwd, &pg, &["semantic", "info", semantic]))["sources_active"], false);
    assert!(!cli(cwd, &pg, &["semantic", "export", "--cas", root_s, semantic]).status.success());
    let inactive = json_ok(cli(cwd, &pg, &["semantic", "related", "--concept", "fixture concept"]));
    assert_eq!(inactive["claims"], serde_json::json!([]));
    assert_eq!(inactive["attempts"][0]["active"], false);
    assert_eq!(inactive["attempts"][0]["manifest"], semantic);
    assert_eq!(json_ok(cli(cwd, &pg, &["semantic", "associate", "--concept", "fixture concept"]))["associations"], serde_json::json!([]));
    assert_eq!(json_ok(cli(cwd, &pg, &["semantic", "revoke", semantic, "--reviewer", "fixture owner", "--evidence", "fixture withdrawal"]))["newly_revoked"], true);

    assert_eq!(json_ok(cli(cwd, &pg, &["procedure", "info", procedure_id]))["sources_active"], false);
    let lookup = json_ok(cli(cwd, &pg, &["procedure", "lookup", "--task", "fixture task"]));
    assert_eq!(lookup["procedures"], serde_json::json!([]));
    assert_eq!(lookup["attempts"][0]["active"], false);
    assert!(!cli(cwd, &pg, &["procedure", "export", "--cas", root_s, procedure_id]).status.success());
    assert_eq!(json_ok(cli(cwd, &pg, &["procedure", "revoke", procedure_id, "--reviewer", "fixture owner", "--evidence", "fixture withdrawal"]))["newly_revoked"], true);

    // Legal deletion is refused until the rights are withdrawn; then every
    // copy goes and the object cannot be stored again.
    let erased_sha = Digest::of(b"charlie charlie charlie").to_hex();
    let recorded = json_ok(cli(cwd, &pg, &["catalog", "provenance", "--object", &erased_sha, "--source", "fixture-source",
        "--status", "approved", "--evidence", "generated fixture", "--transform", "none"]));
    let provenance_id = recorded["provenance_id"].to_string();
    let tombstone = ["catalog", "tombstone", "--cas", root_s, "--reason", "fixture takedown", "--by", "fixture owner", &erased_sha];
    let refused = cli(cwd, &pg, &tombstone);
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("legal deletion refused"));
    json_ok(cli(cwd, &pg, &["catalog", "decide", "--provenance", &provenance_id, "--status", "withdrawn",
        "--evidence", "fixture withdrawal", "--reviewer", "fixture owner"]));
    let erased = json_ok(cli(cwd, &pg, &tombstone));
    assert_eq!((erased["recorded"].as_u64(), erased["files_erased"].as_u64()), (Some(1), Some(1)));
    assert!(!cli(cwd, &pg, &["cas", "put", root_s, "c.bin"]).status.success());
    assert!(!cli(cwd, &pg, &["cas", "cat", root_s, &erased_sha]).status.success());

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
