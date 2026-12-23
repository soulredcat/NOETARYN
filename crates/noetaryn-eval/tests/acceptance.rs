// SPDX-License-Identifier: Apache-2.0
//! The usability acceptance protocol declared from standard input, under the
//! criteria the evaluator fixes (ADR-043).

use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use noetaryn_eval::acceptance::{AcceptanceBinding, AcceptanceProtocol, AcceptanceSpec, ACCEPTANCE_FORMAT};
use noetaryn_eval::protocol::Scoring;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::{fit, ChunkCounts, FIRST_MERGE};
use serde_json::Value;

const EVALUATOR: &str = env!("CARGO_BIN_EXE_noetaryn-evaluator");

fn invoke(state: &Path, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(EVALUATOR).env("NOETARYN_EVAL_STATE", state).args(args)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    // A refused input may close standard input before it is all written.
    let _ = child.stdin.take().unwrap().write_all(input);
    child.wait_with_output().unwrap()
}

fn binding(sessions: usize) -> Value {
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let b = AcceptanceBinding {
        protocol: AcceptanceProtocol { format: ACCEPTANCE_FORMAT.into(), format_version: 1, name: "stage8".into(),
            evaluator_sha256: Digest::of(&fs::read(EVALUATOR).unwrap()), checkpoint_sha256: Digest::of(b"candidate"),
            checkpoint_bytes: 1 << 20, tokenizer: bpe.digest(), scoring: Scoring::Cuda, context_tokens: 1024,
            max_total_positions: 1 << 28,
            spec: AcceptanceSpec { sessions, questions: 3, known: 4, absent: 4, max_answer_tokens: 48 } },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes() };
    serde_json::to_value(b).unwrap()
}

fn bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap()
}

#[test]
fn acceptance_protocols_are_declared_from_standard_input_under_fixed_criteria() {
    let tmp = tempfile::tempdir().unwrap();
    let state = tmp.path().join("state");
    fs::create_dir(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(invoke(&state, &["init"], b"").status.success());
    let declare = ["declare-acceptance", "--protocol", "stage8"];

    let mut relaxed = binding(3000);
    relaxed["protocol"]["spec"]["minimum_accuracy"] = 0.1.into();
    assert!(!invoke(&state, &declare, &bytes(&relaxed)).status.success(), "a declaration cannot carry its own criteria");
    let mut lenient = binding(3000);
    lenient["protocol"]["spec"]["abstentions"] = serde_json::json!(["the"]);
    assert!(!invoke(&state, &declare, &bytes(&lenient)).status.success(), "nor its own abstention expressions");
    let mut other = binding(3000);
    other["protocol"]["name"] = "other".into();
    assert!(!invoke(&state, &declare, &bytes(&other)).status.success(), "the binding names its protocol");
    let mut examiner = binding(3000);
    examiner["protocol"]["evaluator_sha256"] = serde_json::to_value(Digest::of(b"another evaluator")).unwrap();
    assert!(!invoke(&state, &declare, &bytes(&examiner)).status.success(), "the binding names the running evaluator");
    assert!(!invoke(&state, &declare, b"").status.success());

    let first = invoke(&state, &declare, &bytes(&binding(3000)));
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    let envelope: Value = serde_json::from_slice(&first.stdout).unwrap();
    let statement: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
    assert_eq!(statement["kind"], "declare-acceptance");
    assert_eq!(statement["registered"]["spec"]["sessions"], 3000);
    let again = invoke(&state, &declare, &bytes(&binding(3000)));
    assert!(again.status.success());
    assert_eq!(again.stdout, first.stdout, "a repeated declaration returns the first statement");
    assert!(!invoke(&state, &declare, &bytes(&binding(4000))).status.success(), "the name keeps its binding");
    assert!(!invoke(&state, &["score-acceptance", "--protocol", "stage8"], b"not the candidate").status.success());
}
