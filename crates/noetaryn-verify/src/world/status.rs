// SPDX-License-Identifier: Apache-2.0
//! The gold statuses of the claim world: the statuses of V2
//! (docs/research/VERIFICATION.md) decided (crate::support) with the true
//! origins, which the verifier must infer. A claim's strength is 3 if a
//! primary record asserts it, 2 if at least `threshold` distinct origins
//! do, and 1 otherwise.

use super::catalog::{Catalog, Claim};
use super::seeded::{Seeded, Templates};

use crate::support::Statuses;
use crate::time::Interval;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Status {
    /// Direct evidence, and accepted.
    Verified,
    /// Enough independent origins, and accepted.
    Supported,
    /// Accepted on too little support.
    Unverified,
    /// Undecided: conflicting claims of equal strength.
    Disputed,
    /// A later claim with direct evidence succeeds it.
    Superseded,
    /// Rejected by a stronger conflicting claim.
    Refuted,
    /// No record and no conflict.
    Unknown,
}

/// The gold status of every claim of `catalog`: strength 3 for a primary
/// record, 2 for at least `threshold` distinct origins, 1 otherwise.
pub fn gold(catalog: &Catalog, threshold: usize) -> Statuses {
    let n = catalog.claims.len();
    let mut origins = vec![BTreeSet::new(); n];
    let mut recorded = vec![false; n];
    for (a, &origin) in catalog.assertions.iter().zip(&catalog.origins) {
        origins[a.claim as usize].insert(origin);
        recorded[a.claim as usize] |= a.source == 0;
    }
    let strength: Vec<u8> = (0..n).map(|c| if recorded[c] { 3 } else if origins[c].len() >= threshold { 2 } else { 1 }).collect();
    Statuses::decide(catalog, &strength)
}

/// A claim to verify against the catalog, with its gold status and truth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusItem {
    pub text: String,
    pub claim: Claim,
    pub status: Status,
    pub truth: bool,
    pub template: usize,
}

const STATUSES: [Status; 7] = [Status::Verified, Status::Supported, Status::Unverified, Status::Disputed, Status::Superseded, Status::Refuted, Status::Unknown];

/// Draws an item: its status uniformly among those the catalog has, then a
/// claim of that status; a fifth of the items are instead queries of an
/// asserted relation with a value no source gave.
pub fn status_item(g: &mut Seeded, catalog: &Catalog, gold: &Statuses, templates: Templates) -> StatusItem {
    let entities = catalog.names.len() as u64;
    let relations = u64::from(catalog.relations);
    let present: Vec<Status> = STATUSES.iter().copied().filter(|s| *s == Status::Unknown || gold.status.contains(s)).collect();
    let claim = if g.chance(0.2) {
        let base = catalog.claims[g.below(catalog.claims.len() as u64) as usize];
        let value = loop {
            let v = g.below(entities) as u32;
            if v != base.entity && v != base.value {
                break v;
            }
        };
        Claim { value, ..base }
    } else {
        match *g.pick(&present) {
            Status::Unknown => loop {
                let (entity, relation) = (g.below(entities) as u32, g.below(relations) as u32);
                if !gold.slots.contains_key(&(entity, relation)) {
                    let start = g.range(1950, 2000);
                    let value = (entity + 1 + g.below(entities - 1) as u32) % entities as u32;
                    break Claim { entity, relation, value, interval: Interval::new(start, None).expect("unbounded") };
                }
            },
            status => {
                let of: Vec<usize> = (0..catalog.claims.len()).filter(|&c| gold.status[c] == status).collect();
                catalog.claims[*g.pick(&of)]
            }
        }
    };
    let template = templates.draw(g, 4);
    StatusItem { text: render(catalog, &claim, template), status: gold.query(catalog, &claim), truth: catalog.holds(&claim), claim, template }
}

/// An adversarial edit of a status item's claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Edit {
    /// The entity and the value trade places.
    SwappedEntities,
    /// The interval moves by one to five years either way.
    ShiftedDate,
}

/// The item's claim after `edit`, worded alike and labelled anew.
pub fn edited(g: &mut Seeded, catalog: &Catalog, gold: &Statuses, item: &StatusItem, edit: Edit) -> StatusItem {
    let c = item.claim;
    let claim = match edit {
        Edit::SwappedEntities => Claim { entity: c.value, value: c.entity, ..c },
        Edit::ShiftedDate => {
            let k = g.range(1, 5) * if g.chance(0.5) { 1 } else { -1 };
            Claim { interval: Interval::new(c.interval.start() + k, c.interval.end().map(|e| e + k)).expect("a shift keeps the length"), ..c }
        }
    };
    StatusItem { text: render(catalog, &claim, item.template), status: gold.query(catalog, &claim), truth: catalog.holds(&claim), claim, template: item.template }
}

const DOMAINS: [&str; 5] = ["river", "harbor", "mountain", "forest", "desert"];
const ROLES: [&str; 10] = ["mentor", "partner", "rival", "patron", "steward", "envoy", "keeper", "herald", "warden", "scribe"];

/// The name of relation r.
pub fn relation_name(r: u32) -> String {
    format!("{} {}", DOMAINS[(r as usize / ROLES.len()) % DOMAINS.len()], ROLES[r as usize % ROLES.len()])
}

fn render(catalog: &Catalog, c: &Claim, template: usize) -> String {
    let (entity, value, relation) = (&catalog.names[c.entity as usize], &catalog.names[c.value as usize], relation_name(c.relation));
    let start = c.interval.start();
    match (template, c.interval.end()) {
        (0, Some(e)) => format!("From {start} to {e}, the {relation} of {entity} was {value}."),
        (0, None) => format!("Since {start}, the {relation} of {entity} has been {value}."),
        (1, Some(e)) => format!("The {relation} of {entity} was {value} from {start} to {e}."),
        (1, None) => format!("The {relation} of {entity} has been {value} since {start}."),
        (2, Some(e)) => format!("{value} served as the {relation} of {entity} from {start} until {e}."),
        (2, None) => format!("{value} has served as the {relation} of {entity} since {start}."),
        (_, Some(e)) => format!("Between {start} and {e}, {entity} had {value} as its {relation}."),
        (_, None) => format!("{entity} has had {value} as its {relation} since {start}."),
    }
}
