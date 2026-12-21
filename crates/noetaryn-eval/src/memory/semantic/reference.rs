// SPDX-License-Identifier: Apache-2.0
//! Independent audit oracle over sealed metadata. Actual retrieval runs
//! through the catalog; its exact bounded scan and paths must agree here.

use std::collections::BTreeSet;

use noetaryn_catalog::{SemanticAssociation, SemanticAssociations, SemanticInfo, SemanticPathNode, SemanticRelated, SemanticScanEntry};
use noetaryn_store::Digest;

fn incident(entry: &SemanticInfo, roots: &BTreeSet<Digest>) -> bool {
    entry.retained && entry.superseded_by.is_none() &&
        (roots.contains(&entry.subject) || roots.contains(&entry.object))
}

fn attempt(entry: &SemanticInfo, depth: u32) -> SemanticScanEntry {
    SemanticScanEntry { manifest: entry.manifest, record: entry.record, depth, active: entry.active }
}

pub(super) fn related(inventory: &[SemanticInfo], root: Digest, scan_limit: u32) -> SemanticRelated {
    let roots = BTreeSet::from([root]);
    let candidates: Vec<_> = inventory.iter().filter(|entry| incident(entry, &roots)).collect();
    let bounded = &candidates[..candidates.len().min(scan_limit as usize)];
    let attempts = bounded.iter().map(|entry| attempt(entry, 1)).collect();
    let claims: Vec<_> = bounded.iter().filter(|entry| entry.active).map(|entry| (*entry).clone()).collect();
    SemanticRelated { concept: root, scan_limit, scan_limit_reached: candidates.len() > scan_limit as usize,
        scanned: bounded.len(), inactive_sources: bounded.len() - claims.len(), attempts, claims }
}

pub(super) fn associated(inventory: &[SemanticInfo], root: Digest, depth_limit: u32, scan_limit: u32) -> SemanticAssociations {
    let mut nodes = vec![SemanticPathNode { concept: root, depth: 0, from_concept: None, via_claim: None }];
    let mut associations = Vec::new();
    let mut attempts = Vec::new();
    let mut scanned = BTreeSet::new();
    let mut visited = BTreeSet::from([root]);
    for depth in 1..=depth_limit {
        let frontier: BTreeSet<_> = nodes.iter().filter(|node| node.depth == depth - 1).map(|node| node.concept).collect();
        let remaining = scan_limit as usize - scanned.len();
        if frontier.is_empty() || remaining == 0 {
            break;
        }
        // The examiner's ordered metadata is the independent reference
        // source. Select incident records by a linear scan, without the
        // PostgreSQL endpoint indexes or source eligibility implementation.
        let candidates: Vec<_> = inventory.iter().filter(|entry|
            incident(entry, &frontier) && !scanned.contains(&entry.manifest)).take(remaining).collect();
        for entry in candidates {
            scanned.insert(entry.manifest);
            attempts.push(attempt(entry, depth));
            if entry.active {
                let from = [entry.subject, entry.object].into_iter().filter(|id| frontier.contains(id)).min()
                    .expect("reference candidate is incident to its frontier");
                let to = if from == entry.subject { entry.object } else { entry.subject };
                if visited.insert(to) {
                    nodes.push(SemanticPathNode { concept: to, depth, from_concept: Some(from), via_claim: Some(entry.manifest) });
                }
                associations.push(SemanticAssociation { depth, from_concept: from, claim: entry.clone() });
            }
        }
    }
    let examined = scanned.len();
    SemanticAssociations { concept: root, depth_limit, scan_limit,
        depth_budget_exhausted: nodes.iter().any(|node| node.depth == depth_limit),
        scan_budget_exhausted: examined == scan_limit as usize,
        scanned: examined, inactive_sources: examined - associations.len(), attempts, nodes, associations }
}
