// SPDX-License-Identifier: Apache-2.0
//! The index of admitted claims. Only approved units enter it, and the first
//! admitted unit of a claim stays its reference. Units and origins are the
//! caller's ordinals: a unit is one document or record, an origin is the
//! source it came from.

use std::collections::{HashMap, HashSet};

use crate::claims::Claim;
use crate::policy::ClaimRules;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct First {
    unit: u32,
    origin: u32,
}

/// What the index says about the claims of one unit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Lookup {
    /// Claims whose bag is neither admitted nor repeated within the unit.
    pub novel: u32,
    /// Claims already admitted from another origin.
    pub supported: u32,
    /// Numeric claims specific enough to check for conflict.
    pub checked: u32,
    /// Checked claims admitted elsewhere with other values.
    pub conflicts: u32,
    /// The first admitted unit that carries one of the unit's claims.
    pub first_match: Option<u32>,
}

#[derive(Debug, Default)]
pub(crate) struct Knowledge {
    bags: HashMap<u64, First>,
    values: HashMap<u64, (u64, First)>,
}

impl Knowledge {
    pub fn lookup(&self, rules: &ClaimRules, claims: &[Claim], unit: u32, origin: u32) -> Lookup {
        let mut seen = HashSet::new();
        let mut found = Lookup::default();
        for claim in claims {
            match self.bags.get(&claim.bag) {
                Some(first) => {
                    found.supported += u32::from(first.origin != origin);
                    found.first_match = Some(found.first_match.map_or(first.unit, |u| u.min(first.unit)));
                }
                None => found.novel += u32::from(seen.insert(claim.bag)),
            }
            if claim.checked(rules) {
                found.checked += 1;
                let conflict = self.values.get(&claim.masked).is_some_and(|&(values, first)| values != claim.values && first.unit != unit);
                found.conflicts += u32::from(conflict);
            }
        }
        found
    }

    pub fn admit(&mut self, rules: &ClaimRules, claims: &[Claim], unit: u32, origin: u32) {
        let first = First { unit, origin };
        for claim in claims {
            self.bags.entry(claim.bag).or_insert(first);
            if claim.checked(rules) {
                self.values.entry(claim.masked).or_insert((claim.values, first));
            }
        }
    }

    /// Admitted claim bags.
    pub fn len(&self) -> usize {
        self.bags.len()
    }
}
