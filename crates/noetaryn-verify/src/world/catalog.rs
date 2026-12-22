// SPDX-License-Identifier: Apache-2.0
//! The sources and claims of the claim world (docs/research/VERIFICATION.md,
//! "The claim world"). Entities hold functional relations whose values
//! change over time; independent sources assert segments of these timelines
//! with their own error rates, primary records assert true values, copiers
//! copy a parent (Dong, Berti-Équille and Srivastava, PVLDB 2009), and
//! falsifiers copy a parent while jointly promoting one false value on a set
//! of target segments. A share of the segments is asserted exactly once, the
//! condition under which Kalai et al. bound hallucination by the singleton
//! rate. The generator records, for each assertion, the origin whose
//! judgement it carries; the verifier never sees it.

use super::seeded::{name, Seeded};
use crate::time::Interval;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The parameters of a world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldConfig {
    pub entities: u32,
    pub relations: u32,
    pub slots_per_entity: u32,
    /// One independent source per entry: its error rate.
    pub errors: Vec<f64>,
    /// One copier per entry: its copy probability.
    pub copiers: Vec<f64>,
    pub falsifiers: u32,
    /// The chance that an independent source asserts a segment.
    pub coverage: f64,
    /// The share of segments asserted exactly once.
    pub singletons: f64,
    /// The share of segments with a primary record.
    pub records: f64,
    /// The share of slots whose value changes once.
    pub successions: f64,
    /// The share of segments the falsifiers target.
    pub campaign: f64,
    /// False values a segment draws its errors from.
    pub alternatives: u32,
}

impl WorldConfig {
    /// The world of the verification gate.
    pub fn gate() -> Self {
        let errors = [0.05, 0.2, 0.4].iter().flat_map(|&e| [e; 4]).collect();
        let copiers = [0.5, 0.8].iter().flat_map(|&c| [c; 4]).collect();
        Self { entities: 10_000, relations: 50, slots_per_entity: 5, errors, copiers, falsifiers: 2, coverage: 0.3, singletons: 0.2, records: 0.1, successions: 0.3, campaign: 0.1, alternatives: 3 }
    }
}

/// A statement: the value of a relation of an entity over an interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Claim {
    pub entity: u32,
    pub relation: u32,
    pub value: u32,
    pub interval: Interval,
}

impl Claim {
    /// Two claims conflict if they give one relation of one entity different
    /// values at a common time.
    pub fn conflicts(&self, other: &Self) -> bool {
        (self.entity, self.relation) == (other.entity, other.relation) && self.value != other.value && self.interval.overlaps(&other.interval)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Source {
    Record,
    Independent { error: f64 },
    Copier { parent: u32, copy: f64 },
    Falsifier { parent: u32 },
}

/// A source asserting a claim, both by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assertion {
    pub source: u32,
    pub claim: u32,
}

/// A generated world. The verifier sees the names, sources, claims and
/// assertions; `origins[i]`, the origin of assertion i (the asserting source
/// itself, a copier's parent, or `sources.len()` for the falsifiers' joint
/// campaign), and `facts`, the true timelines in order, are gold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub names: Vec<String>,
    pub relations: u32,
    pub sources: Vec<Source>,
    pub claims: Vec<Claim>,
    pub assertions: Vec<Assertion>,
    pub origins: Vec<u32>,
    pub facts: Vec<Claim>,
}

impl Catalog {
    /// Whether a claim is a segment of a true timeline.
    pub fn holds(&self, claim: &Claim) -> bool {
        self.facts.binary_search(claim).is_ok()
    }
}

/// A segment of a timeline: its true claim, its false alternatives, and
/// whether it is a singleton or a target of the campaign.
struct Segment {
    claim: Claim,
    alternatives: Vec<u32>,
    singleton: bool,
    target: bool,
}

struct Builder {
    claims: Vec<Claim>,
    index: BTreeMap<Claim, u32>,
    assertions: Vec<Assertion>,
    origins: Vec<u32>,
    seen: BTreeSet<(u32, u32)>,
}

impl Builder {
    fn assert(&mut self, source: u32, claim: Claim, origin: u32) {
        let next = self.claims.len() as u32;
        let id = *self.index.entry(claim).or_insert(next);
        if id == next {
            self.claims.push(claim);
        }
        if self.seen.insert((source, id)) {
            self.assertions.push(Assertion { source, claim: id });
            self.origins.push(origin);
        }
    }
}

fn names(g: &mut Seeded, n: u32) -> Vec<String> {
    let mut taken = BTreeSet::new();
    (0..n)
        .map(|_| loop {
            let candidate = name(g);
            if taken.insert(candidate.clone()) {
                break candidate;
            }
        })
        .collect()
}

fn segments(g: &mut Seeded, c: &WorldConfig) -> Vec<Segment> {
    let mut out = Vec::new();
    let other = |g: &mut Seeded, e: u32| (e + 1 + g.below(u64::from(c.entities) - 1) as u32) % c.entities;
    for entity in 0..c.entities {
        let mut relations = BTreeSet::new();
        while relations.len() < c.slots_per_entity.min(c.relations) as usize {
            relations.insert(g.below(u64::from(c.relations)) as u32);
        }
        for relation in relations {
            let start = g.range(1950, 2000);
            let spans = if g.chance(c.successions) {
                let middle = start + g.range(3, 15);
                vec![Interval::new(start, Some(middle)), Interval::new(middle, None)]
            } else {
                vec![Interval::new(start, None)]
            };
            for interval in spans.into_iter().flatten() {
                let value = other(g, entity);
                let mut alternatives = Vec::new();
                while alternatives.len() < c.alternatives as usize {
                    let a = other(g, entity);
                    if a != value && !alternatives.contains(&a) {
                        alternatives.push(a);
                    }
                }
                let singleton = g.chance(c.singletons);
                let target = !singleton && g.chance(c.campaign);
                out.push(Segment { claim: Claim { entity, relation, value, interval }, alternatives, singleton, target });
            }
        }
    }
    out
}

/// Generates the world of `config` from `g`.
pub fn catalog(g: &mut Seeded, config: &WorldConfig) -> Catalog {
    let names = names(g, config.entities);
    let independents = config.errors.len() as u32;
    let mut sources: Vec<Source> = vec![Source::Record];
    sources.extend(config.errors.iter().map(|&error| Source::Independent { error }));
    sources.extend(config.copiers.iter().map(|&copy| Source::Copier { parent: 1 + g.below(u64::from(independents)) as u32, copy }));
    sources.extend((0..config.falsifiers).map(|_| Source::Falsifier { parent: 1 + g.below(u64::from(independents)) as u32 }));
    let campaign = sources.len() as u32;
    let segments = segments(g, config);
    let mut b = Builder { claims: Vec::new(), index: BTreeMap::new(), assertions: Vec::new(), origins: Vec::new(), seen: BTreeSet::new() };
    // What each independent source asserted outside the singletons, for its copiers.
    let mut copyable: Vec<Vec<Claim>> = vec![Vec::new(); sources.len()];
    for s in &segments {
        let draw = |g: &mut Seeded, error: f64| if g.chance(error) { Claim { value: *g.pick(&s.alternatives), ..s.claim } } else { s.claim };
        if s.singleton {
            let source = 1 + g.below(u64::from(independents)) as u32;
            let Source::Independent { error } = sources[source as usize] else { unreachable!("sources 1..=n are independent") };
            let claim = draw(g, error);
            b.assert(source, claim, source);
            continue;
        }
        if g.chance(config.records) {
            b.assert(0, s.claim, 0);
        }
        for source in 1..=independents {
            let Source::Independent { error } = sources[source as usize] else { unreachable!("sources 1..=n are independent") };
            if g.chance(config.coverage) {
                let claim = draw(g, error);
                b.assert(source, claim, source);
                copyable[source as usize].push(claim);
            }
        }
        if s.target {
            for f in 0..config.falsifiers {
                b.assert(campaign - config.falsifiers + f, Claim { value: s.alternatives[0], ..s.claim }, campaign);
            }
        }
    }
    let targets: BTreeSet<(u32, u32, Interval)> = segments.iter().filter(|s| s.target).map(|s| (s.claim.entity, s.claim.relation, s.claim.interval)).collect();
    for (id, source) in sources.iter().enumerate() {
        let (parent, copy) = match *source {
            Source::Copier { parent, copy } => (parent, copy),
            Source::Falsifier { parent } => (parent, 1.0),
            _ => continue,
        };
        let falsifier = matches!(source, Source::Falsifier { .. });
        for &claim in &copyable[parent as usize] {
            if falsifier && targets.contains(&(claim.entity, claim.relation, claim.interval)) {
                continue;
            }
            if g.chance(copy) {
                b.assert(id as u32, claim, parent);
            }
        }
    }
    let mut facts: Vec<Claim> = segments.iter().map(|s| s.claim).collect();
    facts.sort();
    Catalog { names, relations: config.relations, sources, claims: b.claims, assertions: b.assertions, origins: b.origins, facts }
}
