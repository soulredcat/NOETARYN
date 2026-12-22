// SPDX-License-Identifier: Apache-2.0
//! Ripple queries over the claim world's true timelines, the second stream
//! of the continual-learning gate (docs/research/CONTINUAL-LEARNING.md):
//! after a fact is learned or edited, its consequences must follow. A query
//! asks, at one year, a relation's value (direct), the entities whose value
//! it is (inverse), the value of a relation of that value (two hops), or a
//! direct query that names the entity by its alias. Answers are sets, since
//! many entities may share a value, and come from the facts alone.

use super::catalog::{Catalog, Claim};
use super::seeded::{name, Seeded};
use super::status::relation_name;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ripple {
    Direct,
    Inverse,
    TwoHops,
    Alias,
}

/// A query, its answer set, and the facts the answer rests on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RippleItem {
    pub text: String,
    pub kind: Ripple,
    pub year: i64,
    pub answer: BTreeSet<u32>,
    pub premises: Vec<Claim>,
}

/// The true facts by (entity, relation), and an alias for every entity.
#[derive(Clone, Debug)]
pub struct Timelines<'a> {
    catalog: &'a Catalog,
    by_slot: BTreeMap<(u32, u32), Vec<&'a Claim>>,
    pub aliases: Vec<String>,
}

impl<'a> Timelines<'a> {
    pub fn new(g: &mut Seeded, catalog: &'a Catalog) -> Self {
        let mut by_slot: BTreeMap<(u32, u32), Vec<&Claim>> = BTreeMap::new();
        for f in &catalog.facts {
            by_slot.entry((f.entity, f.relation)).or_default().push(f);
        }
        let mut taken: BTreeSet<String> = catalog.names.iter().cloned().collect();
        let aliases = (0..catalog.names.len())
            .map(|_| loop {
                let a = format!("{} the Elder", name(g));
                if taken.insert(a.clone()) {
                    break a;
                }
            })
            .collect();
        Self { catalog, by_slot, aliases }
    }

    /// The fact holding for (entity, relation) in `year`.
    fn at(&self, entity: u32, relation: u32, year: i64) -> Option<&'a Claim> {
        self.by_slot.get(&(entity, relation))?.iter().copied().find(|f| f.interval.start() <= year && f.interval.end().is_none_or(|e| year < e))
    }

    /// Draws a query of `kind`; `None` if the drawn fact has no second hop.
    pub fn item(&self, g: &mut Seeded, kind: Ripple) -> Option<RippleItem> {
        let facts = &self.catalog.facts;
        let f = facts[g.below(facts.len() as u64) as usize];
        let year = f.interval.start() + g.range(0, f.interval.end().map_or(10, |e| e - f.interval.start() - 1));
        let names = &self.catalog.names;
        let (r, e, v) = (relation_name(f.relation), &names[f.entity as usize], &names[f.value as usize]);
        let (text, answer, premises) = match kind {
            Ripple::Direct => (format!("In {year}, who was the {r} of {e}?"), BTreeSet::from([f.value]), vec![f]),
            Ripple::Alias => (format!("In {year}, who was the {r} of {}?", self.aliases[f.entity as usize]), BTreeSet::from([f.value]), vec![f]),
            Ripple::Inverse => {
                let holders: Vec<&Claim> = facts.iter().filter(|h| h.relation == f.relation && h.value == f.value && self.at(h.entity, h.relation, year) == Some(h)).collect();
                (format!("In {year}, whose {r} was {v}?"), holders.iter().map(|h| h.entity).collect(), holders.into_iter().copied().collect())
            }
            Ripple::TwoHops => {
                let relations: Vec<u32> = self.by_slot.range((f.value, 0)..(f.value + 1, 0)).map(|(&(_, rel), _)| rel).collect();
                if relations.is_empty() {
                    return None;
                }
                let second = *g.pick(&relations);
                let h = self.at(f.value, second, year)?;
                (format!("In {year}, who was the {} of the {r} of {e}?", relation_name(second)), BTreeSet::from([h.value]), vec![f, *h])
            }
        };
        Some(RippleItem { text, kind, year, answer, premises })
    }
}
