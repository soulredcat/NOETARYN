// SPDX-License-Identifier: Apache-2.0
//! Procedure identity, ordered steps and applicability are independent of review.

use noetaryn_cognition::procedure::{ProcedureRecord, PROCEDURE_FORMAT, PROCEDURAL_COMPONENT};
use noetaryn_cognition::reviewed::MemorySource;
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::concept_identity;
use noetaryn_store::Digest;

fn fixture() -> ProcedureRecord {
    let mut sources = vec![MemorySource { manifest: Digest::of(b"fixture collection"), object: Digest::of(b"reference A") },
        MemorySource { manifest: Digest::of(b"fixture collection"), object: Digest::of(b"reference B") }];
    sources.sort_unstable();
    ProcedureRecord { format: PROCEDURE_FORMAT.into(), format_version: 1,
        task: "divide a bounded collection".into(), skill: "partition collection".into(),
        applicability: "Nonempty collection with comparable items".into(), steps: vec!["Select a pivot".into(),
            "For each item:\n\tcompare the item with the pivot".into(), "Return the two partitions".into()],
        expected_result: "Two disjoint partitions".into(), observed_unix_ms: 200, sources, supersedes: None }
}

#[test]
fn procedural_record_identity_preserves_instruction_order_and_scope() {
    let record = fixture();
    let bytes = record.canonical_bytes().unwrap();
    let digest = Digest::of(&bytes);
    assert_eq!(ProcedureRecord::decode_verified(&bytes, digest).unwrap(), record);
    assert!(ProcedureRecord::decode_verified(&bytes, Digest::of(b"wrong digest")).is_err());
    assert_eq!(record.identities().unwrap().task, concept_identity(&record.task).unwrap());
    let mut reversed = record.clone();
    reversed.sources.reverse();
    assert_eq!(ProcedureRecord::parse(&serde_json::to_vec_pretty(&reversed).unwrap()).unwrap().canonical_bytes().unwrap(), bytes);
    let mut revision = record.clone();
    revision.steps.swap(0, 1);
    revision.supersedes = Some(digest);
    assert_ne!(revision.canonical_bytes().unwrap(), bytes);
    assert_eq!(revision.identities().unwrap(), record.identities().unwrap());
    revision.applicability = "Empty collection".into();
    assert_ne!(revision.identities().unwrap().scope, record.identities().unwrap().scope);
    assert_eq!(revision.identities().unwrap().task, record.identities().unwrap().task);
    let message = CognitiveMessage::new(PROCEDURAL_COMPONENT, Representation::Concept { identity: record.identities().unwrap().task }).unwrap();
    assert!(message.clone().route("semantic-memory").is_err());
    assert_eq!(message.route(PROCEDURAL_COMPONENT).unwrap(), Representation::Concept { identity: record.identities().unwrap().task });
}

#[test]
fn invalid_procedures_cannot_be_encoded_or_admitted_as_canonical_records() {
    let mut record = fixture();
    record.steps.clear();
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    record.steps[1] = "bad\0instruction".into();
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    record.steps = vec!["x".repeat(4096); 64];
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    record.sources.push(record.sources[0]);
    assert!(ProcedureRecord::parse(&serde_json::to_vec(&record).unwrap()).is_err());
    record = fixture();
    record.format_version = 2;
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    let pretty = serde_json::to_vec_pretty(&record).unwrap();
    assert!(ProcedureRecord::decode_verified(&pretty, Digest::of(&pretty)).is_err());
}
