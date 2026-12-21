// SPDX-License-Identifier: Apache-2.0
//! Semantic records preserve explicit scope, source identities and revisions.

use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::{SemanticRecord, SemanticSource, SEMANTIC_COMPONENT, SEMANTIC_FORMAT, concept_identity};
use noetaryn_store::Digest;

fn fixture() -> SemanticRecord {
    let mut sources = vec![SemanticSource { manifest: Digest::of(b"fixture collection"), object: Digest::of(b"fixture observation") },
        SemanticSource { manifest: Digest::of(b"another collection"), object: Digest::of(b"another observation") }];
    sources.sort_unstable();
    SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1, subject: "fixture subject".into(),
        relation: "fixture relationship".into(), object: "fixture object".into(), context: "fixture context".into(),
        observed_unix_ms: 200, valid_from_unix_ms: Some(100), valid_until_unix_ms: Some(300), sources, supersedes: None }
}

#[test]
fn semantic_record_canonical_identity_and_scope() {
    let record = fixture();
    let bytes = record.canonical_bytes().unwrap();
    let digest = Digest::of(&bytes);
    assert_eq!(SemanticRecord::decode_verified(&bytes, digest).unwrap(), record);
    assert!(SemanticRecord::decode_verified(&bytes, Digest::of(b"different bytes")).is_err());
    let mut reversed = record.clone();
    reversed.sources.reverse();
    let normalized = SemanticRecord::parse(&serde_json::to_vec_pretty(&reversed).unwrap()).unwrap();
    assert_eq!(normalized.canonical_bytes().unwrap(), bytes);
    let mut revised = record.clone();
    revised.object = "revised fixture object".into();
    revised.supersedes = Some(digest);
    assert_eq!(record.identities().unwrap().scope, revised.identities().unwrap().scope);
    assert_ne!(record.identities().unwrap().object, revised.identities().unwrap().object);
    assert_ne!(revised.canonical_bytes().unwrap(), bytes);
    revised.context = "different context".into();
    assert_ne!(record.identities().unwrap().scope, revised.identities().unwrap().scope);
    revised.context = record.context.clone();
    revised.valid_until_unix_ms = Some(400);
    assert_ne!(record.identities().unwrap().scope, revised.identities().unwrap().scope);
}

#[test]
fn malformed_semantic_inputs_and_misrouted_concepts_are_refused() {
    let mut record = fixture();
    record.sources.push(record.sources[0]);
    assert!(SemanticRecord::parse(&serde_json::to_vec(&record).unwrap()).is_err());
    record = fixture();
    record.valid_until_unix_ms = record.valid_from_unix_ms;
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    record.format_version = 2;
    assert!(record.canonical_bytes().is_err());
    record = fixture();
    record.subject = "".into();
    assert!(record.canonical_bytes().is_err());
    assert!(concept_identity(" trailing ").is_err());
    assert_ne!(concept_identity("Fixture").unwrap(), concept_identity("fixture").unwrap());
    let identity = concept_identity("fixture").unwrap();
    let request = CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity }).unwrap();
    let encoded = serde_json::to_vec(&request).unwrap();
    let restored: CognitiveMessage<'_> = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(request.route(SEMANTIC_COMPONENT).unwrap(), Representation::Concept { identity });
    assert!(restored.route("language").is_err());
}
