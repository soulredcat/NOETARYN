// SPDX-License-Identifier: Apache-2.0
//! Decisions on corpus units. Every unit is measured on every dimension and
//! checked against every rule of the policy; a unit is rejected for any
//! failed rule, quarantined when its claims conflict with admitted ones, and
//! approved otherwise. Only approved units add their claims to the index.

use serde::{Deserialize, Serialize};

use crate::claims::{claims, Claim};
use crate::knowledge::Knowledge;
use crate::policy::Policy;
use crate::reference::Reference;
use crate::signals::Signals;
use crate::Result;

/// The kinds of corpus unit, each with its own calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Article = 0,
    Dialogue = 1,
}

/// A unit to decide: its text (a dialogue's turns joined by line breaks)
/// and the ordinal of the source it came from.
#[derive(Debug, Clone, Copy)]
pub struct Unit<'a> {
    pub kind: Kind,
    pub text: &'a str,
    pub origin: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    Approved,
    Quarantined,
    Rejected,
}

/// What the claim level found; `first_match` is a unit ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimReport {
    pub claims: u32,
    pub novel: u32,
    pub supported: u32,
    pub checked: u32,
    pub conflicts: u32,
    pub first_match: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub unit: u32,
    pub verdict: Verdict,
    pub reasons: Vec<String>,
    pub signals: Signals,
    pub claims: ClaimReport,
}

/// A unit's measurements before its decision (`Engine::analyze`).
#[derive(Debug, Clone)]
pub struct Analysis {
    reasons: Vec<String>,
    signals: Signals,
    found: Vec<Claim>,
}

#[derive(Debug)]
pub struct Engine {
    policy: Policy,
    reference: Reference,
    knowledge: Knowledge,
    units: u32,
}

impl Engine {
    pub fn new(policy: Policy, reference: Reference) -> Result<Self> {
        reference.check(&policy)?;
        Ok(Self { policy, reference, knowledge: Knowledge::default(), units: 0 })
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Distinct claims admitted so far.
    pub fn admitted_claims(&self) -> usize {
        self.knowledge.len()
    }

    /// The measurements of `unit` that depend only on the policy and the
    /// reference: its rule failures, signals and claims. Computing them
    /// apart, in any order or in parallel, changes no decision.
    pub fn analyze(&self, unit: &Unit) -> Result<Analysis> {
        let thresholds = self.reference.thresholds(unit.kind)?;
        let mut reasons = Vec::new();
        if unit.text.chars().any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n')) {
            reasons.push("control".to_string());
        }
        let signals = Signals::measure(&self.reference, unit.text, self.policy.compression_level);
        for (rule, &limit) in self.policy.rules.iter().zip(thresholds) {
            let value = signals.get(&rule.signal);
            if (rule.bound == "min" && value < limit) || (rule.bound == "max" && value > limit) {
                reasons.push(rule.signal.clone());
            }
        }
        let lower = unit.text.to_lowercase();
        if self.policy.phrases.iter().any(|p| lower.contains(p.as_str())) {
            reasons.push("phrase".into());
        }
        Ok(Analysis { reasons, signals, found: claims(&self.reference, &self.policy.claims, unit.text) })
    }

    /// Decides the next unit from its analysis, against the claims admitted
    /// so far. Units are numbered in decision order, so the same units in
    /// the same order always receive the same decisions.
    pub fn commit(&mut self, origin: u32, analysis: Analysis) -> Result<Decision> {
        let id = self.units;
        self.units = self.units.checked_add(1).ok_or("admission unit capacity exceeded")?;
        let Analysis { mut reasons, signals, found } = analysis;
        let rules = &self.policy.claims;
        let lookup = self.knowledge.lookup(rules, &found, id, origin);
        let n = found.len() as u32;
        if n >= rules.min_claims && 1000 * u64::from(lookup.novel) < u64::from(rules.novelty_per_mille) * u64::from(n) {
            reasons.push("redundant".into());
        }
        let conflict = lookup.conflicts > 0
            && 1000 * u64::from(lookup.conflicts) >= u64::from(rules.conflict_per_mille) * u64::from(lookup.checked);
        let verdict = match (reasons.is_empty(), conflict) {
            (false, _) => Verdict::Rejected,
            (true, true) => Verdict::Quarantined,
            (true, false) => Verdict::Approved,
        };
        if conflict {
            reasons.push("conflict".into());
        }
        if verdict == Verdict::Approved {
            self.knowledge.admit(rules, &found, id, origin);
        }
        Ok(Decision {
            unit: id,
            verdict,
            reasons,
            signals,
            claims: ClaimReport {
                claims: n,
                novel: lookup.novel,
                supported: lookup.supported,
                checked: lookup.checked,
                conflicts: lookup.conflicts,
                first_match: lookup.first_match,
            },
        })
    }

    /// Decides the next unit: its analysis, then its decision.
    pub fn decide(&mut self, unit: &Unit) -> Result<Decision> {
        let analysis = self.analyze(unit)?;
        self.commit(unit.origin, analysis)
    }
}
