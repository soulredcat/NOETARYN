// SPDX-License-Identifier: Apache-2.0
//! Compare native adjacency and multi-hop retrieval under the same scan
//! ceiling, verifying each returned canonical claim once.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, SemanticInfo};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::{MAX_SEMANTIC_RECORD_BYTES, SEMANTIC_COMPONENT};
use noetaryn_store::{Digest, ObjectStore};
use serde::Serialize;

use crate::custody::invalid;

use super::exam::{SemanticMemoryExam, SemanticMemoryProtocol, SemanticQuery, SemanticQueryClass};
use super::reference;
use super::super::scoring::ClassMetrics;

#[derive(Debug, Default, Serialize)]
struct GraphClassMetrics {
    concepts: ClassMetrics,
    claims: ClassMetrics,
}

#[derive(Debug, Default, Serialize)]
struct GraphMetrics {
    classes: BTreeMap<SemanticQueryClass, GraphClassMetrics>,
    scanned_claims: u64,
    inactive_attempts: u64,
    returned_concepts: u64,
    returned_claims: u64,
    scan_limit_reached: u64,
    depth_limit_reached: u64,
    retrieval_seconds: f64,
}

#[derive(Debug)]
struct GraphResult<'a> {
    concepts: Vec<Digest>,
    claims: Vec<&'a SemanticInfo>,
    scanned: usize,
    inactive: usize,
    scan_stop: bool,
    depth_stop: bool,
    seconds: f64,
}

impl GraphMetrics {
    fn add(&mut self, query: &SemanticQuery, result: &GraphResult<'_>) {
        let class = self.classes.entry(query.class).or_default();
        class.concepts.add(&query.relevant_concepts, &result.concepts);
        let claims: Vec<_> = result.claims.iter().map(|entry| entry.manifest).collect();
        class.claims.add(&query.relevant_claims, &claims);
        self.scanned_claims += result.scanned as u64;
        self.inactive_attempts += result.inactive as u64;
        self.returned_concepts += result.concepts.len() as u64;
        self.returned_claims += result.claims.len() as u64;
        self.scan_limit_reached += u64::from(result.scan_stop);
        self.depth_limit_reached += u64::from(result.depth_stop);
        self.retrieval_seconds += result.seconds;
    }

    fn finish(&mut self) {
        for class in self.classes.values_mut() {
            class.concepts.finish();
            class.claims.finish();
        }
    }
}

/// Verify a returned immutable canonical record at most once during the
/// evaluation, rechecking its current review and source eligibility.
#[derive(Default)]
struct VerifiedClaims {
    manifests: BTreeSet<Digest>,
    bytes: u64,
    seconds: f64,
}

impl VerifiedClaims {
    async fn verify(&mut self, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>, claim: &SemanticInfo,
                    byte_limit: u64) -> io::Result<()> {
        if self.manifests.contains(&claim.manifest) {
            return Ok(());
        }
        let started = Instant::now();
        let size = cas.size(&claim.record).map_err(|_| invalid("private semantic record size lookup failed"))?
            .filter(|size| (1..=MAX_SEMANTIC_RECORD_BYTES).contains(size))
            .ok_or_else(|| invalid("private semantic record is missing or oversized"))?;
        if size > byte_limit - self.bytes {
            return Err(invalid("semantic evaluation exceeds the registered verification-byte budget"));
        }
        let bytes = catalog.read_semantic(cas, &claim.manifest).await
            .map_err(|_| invalid("private semantic record verification failed"))?;
        let current = catalog.semantic_info(&claim.manifest).await
            .map_err(|_| invalid("private semantic access recheck failed"))?;
        if bytes.len() as u64 != size || current != *claim {
            return Err(invalid("private semantic record changed or lost access during verification"));
        }
        self.manifests.insert(claim.manifest);
        self.bytes += size;
        self.seconds += started.elapsed().as_secs_f64();
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct SemanticMemoryEvaluation {
    pub inventory_sha256: Digest,
    inventory_claims: usize,
    audited_queries: usize,
    adjacency: GraphMetrics,
    association: GraphMetrics,
    verified_claims: usize,
    verified_bytes: u64,
    verification_seconds: f64,
    preparation_seconds: f64,
    reference_seconds: f64,
    multihop_recall_gain: f64,
    rules: BTreeMap<&'static str, bool>,
    pub accepted: bool,
}

fn adjacent_concepts(root: Digest, claims: &[SemanticInfo]) -> Vec<Digest> {
    let mut distinct = BTreeSet::from([root]);
    claims.iter().map(|claim| if claim.subject == root { claim.object } else { claim.subject })
        .filter(|id| distinct.insert(*id)).collect()
}

pub async fn evaluate_semantic_memory(catalog: &mut Catalog, cas: Arc<dyn ObjectStore>,
                                      protocol: &SemanticMemoryProtocol, exam: &SemanticMemoryExam) -> io::Result<SemanticMemoryEvaluation> {
    let started = Instant::now();
    exam.validate(protocol)?;
    exam.check_catalog(catalog).await?;
    let preparation_seconds = started.elapsed().as_secs_f64();
    let mut adjacency = GraphMetrics::default();
    let mut association = GraphMetrics::default();
    let mut verified = VerifiedClaims::default();
    let mut reference_seconds = 0.0;
    for query in &exam.queries {
        let started = Instant::now();
        let expected_related = reference::related(&exam.claims, query.root, protocol.scan_limit);
        let expected_associated = reference::associated(&exam.claims, query.root, protocol.depth_limit, protocol.scan_limit);
        reference_seconds += started.elapsed().as_secs_f64();
        let message = || CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity: query.root });
        let started = Instant::now();
        let related = catalog.related_semantic(message()?, protocol.scan_limit).await
            .map_err(|_| invalid("private semantic adjacency retrieval failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if related != expected_related {
            return Err(invalid("native adjacency scan differs from the sealed graph"));
        }
        adjacency.add(query, &GraphResult { concepts: adjacent_concepts(query.root, &related.claims),
            claims: related.claims.iter().collect(), scanned: related.scanned, inactive: related.inactive_sources,
            scan_stop: related.scan_limit_reached, depth_stop: false, seconds });

        let started = Instant::now();
        let associated = catalog.associate_semantic(message()?, protocol.depth_limit, protocol.scan_limit).await
            .map_err(|_| invalid("private semantic association traversal failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if associated != expected_associated {
            return Err(invalid("native association scan or discovery paths differ from the sealed graph"));
        }
        association.add(query, &GraphResult {
            concepts: associated.nodes.iter().skip(1).map(|node| node.concept).collect(),
            claims: associated.associations.iter().map(|entry| &entry.claim).collect(), scanned: associated.scanned,
            inactive: associated.inactive_sources, scan_stop: associated.scan_budget_exhausted,
            depth_stop: associated.depth_budget_exhausted, seconds,
        });
        for claim in related.claims.iter().chain(associated.associations.iter().map(|entry| &entry.claim)) {
            verified.verify(catalog, Arc::clone(&cas), claim, protocol.max_verified_bytes).await?;
        }
    }
    exam.check_catalog(catalog).await?;
    adjacency.finish();
    association.finish();
    let direct = &association.classes[&SemanticQueryClass::Direct];
    let multi = &association.classes[&SemanticQueryClass::Multihop];
    let absent = &association.classes[&SemanticQueryClass::Absent];
    let gain = multi.concepts.mean_recall.unwrap_or_default()
        - adjacency.classes[&SemanticQueryClass::Multihop].concepts.mean_recall.unwrap_or_default();
    let rules = BTreeMap::from([
        ("direct_recall", direct.concepts.mean_recall.unwrap_or_default() >= protocol.minimum_direct_recall),
        ("multihop_recall", multi.concepts.mean_recall.unwrap_or_default() >= protocol.minimum_multihop_recall),
        ("claim_recall", (direct.claims.mean_recall.unwrap_or_default() + multi.claims.mean_recall.unwrap_or_default()) / 2.0
            >= protocol.minimum_claim_recall),
        ("absent_hit_rate", absent.claims.nonempty_rate.map_or(0.0, |rate| rate.rate) <= protocol.maximum_absent_hit_rate),
        ("multihop_gain", gain >= protocol.minimum_multihop_gain),
    ]);
    Ok(SemanticMemoryEvaluation {
        inventory_sha256: Digest::of(&serde_json::to_vec(&exam.claims).map_err(io::Error::other)?),
        inventory_claims: exam.claims.len(), audited_queries: exam.queries.len(), adjacency, association,
        verified_claims: verified.manifests.len(), verified_bytes: verified.bytes, verification_seconds: verified.seconds,
        preparation_seconds, reference_seconds, multihop_recall_gain: gain, accepted: rules.values().all(|passed| *passed), rules,
    })
}
