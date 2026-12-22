// SPDX-License-Identifier: Apache-2.0
//! Claim statuses from strengths, and V2's strengths: support discounted
//! for dependence (docs/research/VERIFICATION.md).
//!
//! [`Statuses::decide`] turns strengths into the seven statuses: a claim
//! attacks a conflicting one of no greater strength, so the stronger side
//! of a conflict wins and equals stay undecided (preference-based
//! argumentation, Amgoud and Cayrol 2002), and the statuses follow from the
//! grounded labelling. The claim world's gold decides with the true
//! origins; [`support`] decides with what a verifier sees: the claims each
//! source asserts, which sources are primary records, and the provenance
//! edges on record.
//! - The copy probability P(s ~ s') of two sources follows Dong,
//!   Berti-Équille and Srivastava (VLDB 2009): shared true values, shared
//!   false values and different values weigh a copying hypothesis against
//!   independence. Shared accepted claims count as true, shared refuted or
//!   superseded ones as false, and conflicting claims as different; a
//!   provenance edge sets P = 1.
//! - N_eff(a) = Σ_{s∈S(a)} Π_{s'∈Pre(s)} (1 − c · P(s ~ s')), with S(a)
//!   in source order and Pre(s) the sources before s.
//! - Strength 3 for a primary record, 2 for N_eff ≥ τ, 1 otherwise.
//!
//! Statuses and copy probabilities are recomputed from each other, from
//! independence, until the statuses repeat, at most `rounds` times.

use crate::argue::{Framework, Label};
use crate::world::{Catalog, Claim, Source, Status};
use std::collections::{BTreeMap, BTreeSet};

/// Every claim's status and label, and the claims of each (entity,
/// relation) slot.
#[derive(Clone, Debug)]
pub struct Statuses {
    pub status: Vec<Status>,
    labels: Vec<Label>,
    pub(crate) slots: BTreeMap<(u32, u32), Vec<u32>>,
}

impl Statuses {
    /// The statuses of `catalog`'s claims given their strengths (3 direct
    /// evidence, 2 enough support, 1 less).
    pub fn decide(catalog: &Catalog, strength: &[u8]) -> Self {
        let n = catalog.claims.len();
        let mut slots: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for (i, c) in catalog.claims.iter().enumerate() {
            slots.entry((c.entity, c.relation)).or_default().push(i as u32);
        }
        let mut attacks = Vec::new();
        for members in slots.values() {
            for &a in members {
                for &b in members {
                    let (ca, cb) = (&catalog.claims[a as usize], &catalog.claims[b as usize]);
                    if ca.conflicts(cb) && strength[a as usize] >= strength[b as usize] {
                        attacks.push((a as usize, b as usize));
                    }
                }
            }
        }
        let labels = Framework { arguments: n, attacks }.grounded().expect("attacks name claims");
        let status = (0..n)
            .map(|c| {
                let claim = &catalog.claims[c];
                let superseded = slots[&(claim.entity, claim.relation)].iter().any(|&d| {
                    let later = &catalog.claims[d as usize];
                    strength[d as usize] == 3 && later.value != claim.value && claim.interval.end().is_some_and(|e| later.interval.start() >= e)
                });
                match (labels[c], strength[c]) {
                    (Label::Out, _) => Status::Refuted,
                    _ if superseded => Status::Superseded,
                    (Label::Undecided, _) => Status::Disputed,
                    (Label::In, 3) => Status::Verified,
                    (Label::In, 2) => Status::Supported,
                    (Label::In, _) => Status::Unverified,
                }
            })
            .collect();
        Self { status, labels, slots }
    }

    /// The status of a claim, asserted or not: a query no source asserted
    /// is refuted by an accepted conflicting claim, disputed if its
    /// conflicts are undecided, and unknown otherwise.
    pub fn query(&self, catalog: &Catalog, claim: &Claim) -> Status {
        let members = self.slots.get(&(claim.entity, claim.relation)).map_or(&[][..], Vec::as_slice);
        if let Some(&c) = members.iter().find(|&&c| catalog.claims[c as usize] == *claim) {
            return self.status[c as usize];
        }
        let conflicts: Vec<Label> = members.iter().filter(|&&c| catalog.claims[c as usize].conflicts(claim)).map(|&c| self.labels[c as usize]).collect();
        if conflicts.contains(&Label::In) {
            Status::Refuted
        } else if conflicts.contains(&Label::Undecided) {
            Status::Disputed
        } else {
            Status::Unknown
        }
    }
}

/// The parameters of V2: Dong et al.'s prior of dependence and copy rate,
/// the false values of a slot, τ, the bounds of a source's error rate, and
/// the rounds at most.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyModel {
    pub prior: f64,
    pub copy: f64,
    pub false_values: f64,
    pub threshold: f64,
    pub error: (f64, f64),
    pub rounds: usize,
}

impl CopyModel {
    /// Dong et al.'s defaults (α = 0.2, c = 0.8) with the claim world's three
    /// false values per segment and τ = 2.
    pub fn gate() -> Self {
        Self { prior: 0.2, copy: 0.8, false_values: 3.0, threshold: 2.0, error: (0.01, 0.5), rounds: 10 }
    }
}

/// V2's verdicts: every claim's N_eff and status, and the copy probability
/// of every pair of sources that assert a claim of a common slot.
#[derive(Clone, Debug)]
pub struct Support {
    pub n_eff: Vec<f64>,
    pub dependence: BTreeMap<(u32, u32), f64>,
    pub statuses: Statuses,
    pub rounds: usize,
}

/// V2 over `catalog`, with `provenance` the recorded (copy, original)
/// source pairs (none when provenance is stripped).
pub fn support(catalog: &Catalog, model: &CopyModel, provenance: &[(u32, u32)]) -> Support {
    let n = catalog.claims.len();
    let mut asserted: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let mut by_source: Vec<Asserts> = vec![Asserts::default(); catalog.sources.len()];
    for a in &catalog.assertions {
        asserted[a.claim as usize].insert(a.source);
        let (into, claim) = (&mut by_source[a.source as usize], &catalog.claims[a.claim as usize]);
        if into.claims.insert(a.claim) {
            into.slots.entry((claim.entity, claim.relation)).or_default().push(a.claim);
        }
    }
    let recorded: Vec<bool> = asserted.iter().map(|s| s.iter().any(|&x| matches!(catalog.sources[x as usize], Source::Record))).collect();
    let edges: BTreeSet<(u32, u32)> = provenance.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    let pairs = source_pairs(catalog, &asserted);
    let mut dependence: BTreeMap<(u32, u32), f64> = pairs.iter().map(|&p| (p, if edges.contains(&p) { 1.0 } else { 0.0 })).collect();
    let mut statuses: Option<Statuses> = None;
    let mut n_eff = vec![0.0; n];
    for round in 1..=model.rounds.max(1) {
        for (c, sources) in asserted.iter().enumerate() {
            let order: Vec<u32> = sources.iter().copied().collect();
            n_eff[c] = order.iter().enumerate().map(|(i, &s)| order[..i].iter().map(|&p| 1.0 - model.copy * dependence.get(&(p.min(s), p.max(s))).copied().unwrap_or(0.0)).product::<f64>()).sum();
        }
        let strength: Vec<u8> = (0..n).map(|c| if recorded[c] { 3 } else if n_eff[c] >= model.threshold { 2 } else { 1 }).collect();
        let next = Statuses::decide(catalog, &strength);
        if statuses.as_ref().is_some_and(|s| s.status == next.status) {
            return Support { n_eff, dependence, statuses: next, rounds: round };
        }
        for (&(a, b), p) in dependence.iter_mut() {
            if !edges.contains(&(a, b)) {
                *p = copy_probability(catalog, &next, &by_source, (a, b), model);
            }
        }
        statuses = Some(next);
    }
    Support { n_eff, dependence, statuses: statuses.expect("one round ran"), rounds: model.rounds.max(1) }
}

/// The claims a source asserts, also by (entity, relation) slot.
#[derive(Clone, Debug, Default)]
struct Asserts {
    claims: BTreeSet<u32>,
    slots: BTreeMap<(u32, u32), Vec<u32>>,
}

/// The pairs of sources, smaller index first, that assert claims of a
/// common slot.
fn source_pairs(catalog: &Catalog, asserted: &[BTreeSet<u32>]) -> BTreeSet<(u32, u32)> {
    let mut by_slot: BTreeMap<(u32, u32), BTreeSet<u32>> = BTreeMap::new();
    for (c, sources) in asserted.iter().enumerate() {
        let claim = &catalog.claims[c];
        by_slot.entry((claim.entity, claim.relation)).or_default().extend(sources);
    }
    let mut pairs = BTreeSet::new();
    for sources in by_slot.values() {
        let s: Vec<u32> = sources.iter().copied().collect();
        for (i, &a) in s.iter().enumerate() {
            pairs.extend(s[i + 1..].iter().map(|&b| (a, b)));
        }
    }
    pairs
}

/// A source's error rate: the share of its claims refuted or superseded,
/// with one of each added, within the model's bounds.
fn error_rate(statuses: &Statuses, source: &Asserts, model: &CopyModel) -> f64 {
    let wrong = source.claims.iter().filter(|&&c| matches!(statuses.status[c as usize], Status::Refuted | Status::Superseded)).count();
    ((wrong as f64 + 1.0) / (source.claims.len() as f64 + 2.0)).clamp(model.error.0, model.error.1)
}

/// Dong et al.'s posterior that two sources are dependent, from their
/// shared true and false values and their different values.
fn copy_probability(catalog: &Catalog, statuses: &Statuses, by_source: &[Asserts], (a, b): (u32, u32), model: &CopyModel) -> f64 {
    let (ca, cb) = (&by_source[a as usize], &by_source[b as usize]);
    let (mut shared_true, mut shared_false, mut different) = (0.0, 0.0, 0.0);
    for &c in ca.claims.intersection(&cb.claims) {
        match statuses.status[c as usize] {
            Status::Verified | Status::Supported | Status::Unverified => shared_true += 1.0,
            Status::Refuted | Status::Superseded => shared_false += 1.0,
            Status::Disputed | Status::Unknown => {}
        }
    }
    for (slot, xs) in &ca.slots {
        if let Some(ys) = cb.slots.get(slot) {
            different += xs.iter().filter(|&&x| ys.iter().any(|&y| catalog.claims[x as usize].conflicts(&catalog.claims[y as usize]))).count() as f64;
        }
    }
    let e = (error_rate(statuses, ca, model) + error_rate(statuses, cb, model)) / 2.0;
    let (c, nf) = (model.copy, model.false_values);
    let true_ratio = (c * (1.0 - e) + (1.0 - c) * (1.0 - e).powi(2)) / (1.0 - e).powi(2);
    let false_ratio = (c * e + (1.0 - c) * e * e / nf) / (e * e / nf);
    let log_odds = (model.prior / (1.0 - model.prior)).ln() + shared_true * true_ratio.ln() + shared_false * false_ratio.ln() + different * (1.0 - c).ln();
    1.0 / (1.0 + (-log_odds).exp())
}
