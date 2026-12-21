// SPDX-License-Identifier: Apache-2.0
//! Compare native adjacency and multi-hop retrieval under the same scan
//! ceiling, verifying each returned canonical claim once.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::Arc;
use std::time::Instant;

use noetaryn_catalog::{Catalog, SemanticAssociations, SemanticInfo, SemanticRelated};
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
    records: Option<BTreeMap<Digest, Vec<u8>>>,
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
        if let Some(records) = &mut self.records {
            records.insert(claim.manifest, bytes);
        }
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

/// Shared, sealed retrieval and reference audit. Language-context evaluation
/// retains the verified canonical bytes within the same verification budget.
pub(super) struct SemanticAudit<'a> {
    protocol: &'a SemanticMemoryProtocol,
    exam: &'a SemanticMemoryExam,
    adjacency: GraphMetrics,
    association: GraphMetrics,
    verified: VerifiedClaims,
    preparation_seconds: f64,
    reference_seconds: f64,
    audited_queries: usize,
}

impl<'a> SemanticAudit<'a> {
    pub async fn prepare(catalog: &mut Catalog, protocol: &'a SemanticMemoryProtocol,
                         exam: &'a SemanticMemoryExam, retain_records: bool) -> io::Result<Self> {
        let started = Instant::now();
        exam.validate(protocol)?;
        exam.check_catalog(catalog).await?;
        Ok(Self { protocol, exam, adjacency: GraphMetrics::default(), association: GraphMetrics::default(),
            verified: VerifiedClaims { records: retain_records.then(BTreeMap::new), ..VerifiedClaims::default() },
            preparation_seconds: started.elapsed().as_secs_f64(), reference_seconds: 0.0, audited_queries: 0 })
    }

    pub async fn retrieve_next(&mut self, catalog: &mut Catalog, cas: Arc<dyn ObjectStore>)
        -> io::Result<(SemanticRelated, SemanticAssociations)> {
        let query = self.exam.queries.get(self.audited_queries)
            .ok_or_else(|| invalid("semantic audit exceeds its registered queries"))?;
        let protocol = self.protocol;
        let started = Instant::now();
        let expected_related = reference::related(&self.exam.claims, query.root, protocol.scan_limit);
        let expected_associated = reference::associated(&self.exam.claims, query.root, protocol.depth_limit, protocol.scan_limit);
        self.reference_seconds += started.elapsed().as_secs_f64();
        let message = || CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity: query.root });
        let started = Instant::now();
        let related = catalog.related_semantic(message()?, protocol.scan_limit).await
            .map_err(|_| invalid("private semantic adjacency retrieval failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if related != expected_related {
            return Err(invalid("native adjacency scan differs from the sealed graph"));
        }
        self.adjacency.add(query, &GraphResult { concepts: adjacent_concepts(query.root, &related.claims),
            claims: related.claims.iter().collect(), scanned: related.scanned, inactive: related.inactive_sources,
            scan_stop: related.scan_limit_reached, depth_stop: false, seconds });

        let started = Instant::now();
        let associated = catalog.associate_semantic(message()?, protocol.depth_limit, protocol.scan_limit).await
            .map_err(|_| invalid("private semantic association traversal failed"))?;
        let seconds = started.elapsed().as_secs_f64();
        if associated != expected_associated {
            return Err(invalid("native association scan or discovery paths differ from the sealed graph"));
        }
        self.association.add(query, &GraphResult {
            concepts: associated.nodes.iter().skip(1).map(|node| node.concept).collect(),
            claims: associated.associations.iter().map(|entry| &entry.claim).collect(), scanned: associated.scanned,
            inactive: associated.inactive_sources, scan_stop: associated.scan_budget_exhausted,
            depth_stop: associated.depth_budget_exhausted, seconds,
        });
        for claim in related.claims.iter().chain(associated.associations.iter().map(|entry| &entry.claim)) {
            self.verified.verify(catalog, Arc::clone(&cas), claim, protocol.max_verified_bytes).await?;
        }
        self.audited_queries += 1;
        Ok((related, associated))
    }

    /// Reuse the exact bytes verified by the retrieval audit, checking
    /// current access again before supplying them to a language context.
    pub async fn cached_record(&self, catalog: &mut Catalog, claim: &SemanticInfo) -> io::Result<&[u8]> {
        let bytes = self.verified.records.as_ref().and_then(|records| records.get(&claim.manifest))
            .ok_or_else(|| invalid("semantic context requested a claim outside its verified record cache"))?;
        let current = catalog.semantic_info(&claim.manifest).await
            .map_err(|_| invalid("private semantic context access recheck failed"))?;
        if !current.active || current != *claim {
            return Err(invalid("private semantic context claim changed or lost access"));
        }
        Ok(bytes)
    }

    pub async fn finish(mut self, catalog: &mut Catalog) -> io::Result<SemanticMemoryEvaluation> {
        if self.audited_queries != self.exam.queries.len() {
            return Err(invalid("semantic audit did not execute every sealed query"));
        }
        self.exam.check_catalog(catalog).await?;
        self.adjacency.finish();
        self.association.finish();
        let direct = &self.association.classes[&SemanticQueryClass::Direct];
        let multi = &self.association.classes[&SemanticQueryClass::Multihop];
        let absent = &self.association.classes[&SemanticQueryClass::Absent];
        let gain = multi.concepts.mean_recall.unwrap_or_default()
            - self.adjacency.classes[&SemanticQueryClass::Multihop].concepts.mean_recall.unwrap_or_default();
        let p = self.protocol;
        let rules = BTreeMap::from([
            ("direct_recall", direct.concepts.mean_recall.unwrap_or_default() >= p.minimum_direct_recall),
            ("multihop_recall", multi.concepts.mean_recall.unwrap_or_default() >= p.minimum_multihop_recall),
            ("claim_recall", (direct.claims.mean_recall.unwrap_or_default() + multi.claims.mean_recall.unwrap_or_default()) / 2.0
                >= p.minimum_claim_recall),
            ("absent_hit_rate", absent.claims.nonempty_rate.map_or(0.0, |rate| rate.rate) <= p.maximum_absent_hit_rate),
            ("multihop_gain", gain >= p.minimum_multihop_gain),
        ]);
        Ok(SemanticMemoryEvaluation {
            inventory_sha256: Digest::of(&serde_json::to_vec(&self.exam.claims).map_err(io::Error::other)?),
            inventory_claims: self.exam.claims.len(), audited_queries: self.audited_queries,
            adjacency: self.adjacency, association: self.association,
            verified_claims: self.verified.manifests.len(), verified_bytes: self.verified.bytes,
            verification_seconds: self.verified.seconds, preparation_seconds: self.preparation_seconds,
            reference_seconds: self.reference_seconds, multihop_recall_gain: gain,
            accepted: rules.values().all(|passed| *passed), rules,
        })
    }
}

pub async fn evaluate_semantic_memory(catalog: &mut Catalog, cas: Arc<dyn ObjectStore>,
                                      protocol: &SemanticMemoryProtocol, exam: &SemanticMemoryExam) -> io::Result<SemanticMemoryEvaluation> {
    let mut audit = SemanticAudit::prepare(catalog, protocol, exam, false).await?;
    for _ in &exam.queries {
        audit.retrieve_next(catalog, Arc::clone(&cas)).await?;
    }
    audit.finish(catalog).await
}
