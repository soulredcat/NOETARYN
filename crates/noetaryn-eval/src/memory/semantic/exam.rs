// SPDX-License-Identifier: Apache-2.0
//! Sealed reviewed-graph protocols and examiner-provided relevance judgments.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;

use noetaryn_catalog::{Catalog, SemanticInfo};
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::custody::{check_name, invalid};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticMemoryProtocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub evaluator_sha256: Digest,
    pub scan_limit: u32,
    pub depth_limit: u32,
    pub max_total_scanned_claims: u64,
    pub max_verified_bytes: u64,
    pub minimum_queries_per_class: usize,
    pub minimum_direct_recall: f64,
    pub minimum_multihop_recall: f64,
    pub minimum_claim_recall: f64,
    pub maximum_absent_hit_rate: f64,
    pub minimum_multihop_gain: f64,
}

impl SemanticMemoryProtocol {
    pub fn validate(&self) -> io::Result<()> {
        check_name("semantic memory protocol", &self.name, 64)?;
        let rates = [self.minimum_direct_recall, self.minimum_multihop_recall, self.minimum_claim_recall,
            self.maximum_absent_hit_rate, self.minimum_multihop_gain];
        if self.format != "noetaryn.semantic-memory-protocol" || self.format_version != 1
            || !(1..=1_000).contains(&self.scan_limit) || !(1..=8).contains(&self.depth_limit)
            || !(1..=2_000_000).contains(&self.max_total_scanned_claims)
            || !(1..=1 << 34).contains(&self.max_verified_bytes)
            || !(1..=333).contains(&self.minimum_queries_per_class)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate)) {
            return Err(invalid("invalid semantic memory protocol, budget or rule"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticQueryClass {
    Direct,
    Multihop,
    Absent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticQuery {
    pub class: SemanticQueryClass,
    pub root: Digest,
    pub relevant_concepts: BTreeSet<Digest>,
    pub relevant_claims: BTreeSet<Digest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticMemoryExam {
    pub format: String,
    pub format_version: u32,
    /// Complete reviewed inventory, including historical and inaccessible
    /// claims, in manifest digest order.
    pub claims: Vec<SemanticInfo>,
    pub queries: Vec<SemanticQuery>,
}

fn distances(root: Digest, adjacency: &BTreeMap<Digest, BTreeSet<Digest>>) -> BTreeMap<Digest, usize> {
    let mut depths = BTreeMap::from([(root, 0)]);
    let mut queue = VecDeque::from([root]);
    while let Some(from) = queue.pop_front() {
        let depth = depths[&from] + 1;
        for &to in adjacency.get(&from).into_iter().flatten() {
            if let std::collections::btree_map::Entry::Vacant(entry) = depths.entry(to) {
                entry.insert(depth);
                queue.push_back(to);
            }
        }
    }
    depths
}

impl SemanticMemoryExam {
    pub fn validate(&self, protocol: &SemanticMemoryProtocol) -> io::Result<()> {
        protocol.validate()?;
        if self.format != "noetaryn.semantic-memory-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.claims.len()) || !(1..=1_000).contains(&self.queries.len())
            || self.claims.windows(2).any(|pair| pair[0].manifest >= pair[1].manifest) {
            return Err(invalid("invalid semantic exam format, inventory order or item count"));
        }
        // Reserve the complete scan allowance for both comparisons per query.
        if 2 * protocol.scan_limit as u64 * self.queries.len() as u64 > protocol.max_total_scanned_claims {
            return Err(invalid("semantic exam exceeds its registered total scan allowance"));
        }
        let mut adjacency: BTreeMap<Digest, BTreeSet<Digest>> = BTreeMap::new();
        let mut active = BTreeMap::new();
        for entry in &self.claims {
            if entry.active != (entry.retained && entry.sources_active && entry.superseded_by.is_none())
                || entry.readable != (entry.retained && entry.sources_active)
                || (entry.revoked && entry.retained) || entry.sources.is_empty() {
                return Err(invalid("inconsistent sealed semantic access metadata"));
            }
            if entry.active {
                adjacency.entry(entry.subject).or_default().insert(entry.object);
                adjacency.entry(entry.object).or_default().insert(entry.subject);
                active.insert(entry.manifest, entry);
            }
        }
        let mut roots = BTreeSet::new();
        for query in &self.queries {
            let absent = query.class == SemanticQueryClass::Absent;
            if !roots.insert(query.root) || query.relevant_concepts.contains(&query.root)
                || query.relevant_concepts.is_empty() != absent || query.relevant_claims.is_empty() != absent {
                return Err(invalid("invalid semantic query or relevance set"));
            }
            if absent {
                continue;
            }
            let depths = distances(query.root, &adjacency);
            if query.relevant_concepts.iter().any(|target| !depths.contains_key(target))
                || (query.class == SemanticQueryClass::Direct && query.relevant_concepts.iter().any(|target| depths[target] != 1))
                || (query.class == SemanticQueryClass::Multihop && !query.relevant_concepts.iter().any(|target| depths[target] > 1)) {
                return Err(invalid("semantic target relevance does not match its active graph or query class"));
            }
            for id in &query.relevant_claims {
                let entry = active.get(id).ok_or_else(|| invalid("semantic relevance names an inaccessible or historical claim"))?;
                if !depths.contains_key(&entry.subject) || !depths.contains_key(&entry.object)
                    || (query.class == SemanticQueryClass::Direct && entry.subject != query.root && entry.object != query.root) {
                    return Err(invalid("semantic claim relevance lies outside its query graph"));
                }
            }
        }
        for class in [SemanticQueryClass::Direct, SemanticQueryClass::Multihop, SemanticQueryClass::Absent] {
            if self.queries.iter().filter(|query| query.class == class).count() < protocol.minimum_queries_per_class {
                return Err(invalid("insufficient private semantic queries in a declared class"));
            }
        }
        Ok(())
    }

    pub(super) async fn check_catalog(&self, catalog: &mut Catalog) -> io::Result<()> {
        let inventory = catalog.semantic_inventory(None, self.claims.len() as u32 + 1).await
            .map_err(|_| invalid("private semantic inventory failed"))?;
        if inventory != self.claims {
            return Err(invalid("private semantic inventory differs from the sealed graph"));
        }
        Ok(())
    }
}
