// SPDX-License-Identifier: Apache-2.0
//! Ripple queries over the claim world's true timelines, the second stream
//! of the continual-learning gate (docs/research/CONTINUAL-LEARNING.md):
//! after a fact is learned or edited, its consequences must follow. A query
//! asks, at one year, a relation's value (direct), the entities whose value
//! it is (inverse), the value of a relation of that value (two hops), or a
//! direct query that names the entity by its alias. Answers are sets, since
//! many entities may share a value, and come from the facts alone.
//!
//! A year swap, in the form of Atlas's temporal index swap (Izacard et al.,
//! arXiv:2208.03299), is the retrieval gate's measure of knowledge growth
//! (docs/research/RETRIEVAL.md): the store of the facts true in one year is
//! replaced by the store of a later year, without retraining. Its questions
//! name no year, so the store in use decides the answer, and each says
//! whether its slot kept its value, changed it or first held one.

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

/// How a slot's value moves between the two stores of a year swap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Change {
    Kept,
    Changed,
    Added,
}

/// A question of a year swap: the value of one slot, `before` in the
/// earlier store (none if the slot held nothing yet) and `after` in the
/// later one, which holds `fact`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwapItem {
    pub text: String,
    pub change: Change,
    pub before: Option<u32>,
    pub after: u32,
    pub fact: Claim,
}

/// The stores of two years and a question for every slot of the later one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct YearSwap {
    pub old: Vec<Claim>,
    pub new: Vec<Claim>,
    pub items: Vec<SwapItem>,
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

    /// The store of `year`: the true fact of every slot that holds one then.
    pub fn store(&self, year: i64) -> Vec<Claim> {
        self.by_slot.keys().filter_map(|&(entity, relation)| self.at(entity, relation, year)).copied().collect()
    }

    /// The year swap from the store of `before` to the store of `after`. A
    /// slot never stops holding a value, so the earlier store's slots are
    /// all among the later one's.
    pub fn swap(&self, before: i64, after: i64) -> YearSwap {
        assert!(before < after, "a swap moves forward in time");
        let (old, new) = (self.store(before), self.store(after));
        let names = &self.catalog.names;
        let items = new
            .iter()
            .map(|&fact| {
                let was = self.at(fact.entity, fact.relation, before).map(|c| c.value);
                let change = match was {
                    None => Change::Added,
                    Some(v) if v == fact.value => Change::Kept,
                    Some(_) => Change::Changed,
                };
                let text = format!("Who is the {} of {}?", relation_name(fact.relation), names[fact.entity as usize]);
                SwapItem { text, change, before: was, after: fact.value, fact }
            })
            .collect();
        YearSwap { old, new, items }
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
