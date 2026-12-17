// SPDX-License-Identifier: Apache-2.0
//! Mechanical application of the pre-registered G1 decision rules
//! (docs/experiments/G1.md, protocol g1-prereg-1) to evaluation reports. No judgement is
//! involved: every hypothesis is a fixed comparison of rates or Wilson 95%
//! intervals, and the inputs are the reports themselves.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::evaluation::scoring::Metrics;
use crate::evaluation::stats::Proportion;

pub const ATTRACTOR_CONDITIONS: [&str; 2] = ["prepositional_attractor", "relative_clause_attractor"];
pub const FAMILIES: [&str; 3] = ["reverse", "add", "chain"];
/// Control validity margin: the label-shuffled control may exceed the
/// majority baseline by at most this much on any family.
pub const CONTROL_MARGIN: f64 = 0.05;

#[derive(Debug, Clone)]
pub struct Inputs {
    /// Candidate runs (seeds), in seed order.
    pub candidates: Vec<(String, Metrics)>,
    pub control: Metrics,
    pub ngram: BTreeMap<usize, Metrics>,
    pub majority_iid: BTreeMap<String, Proportion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Check {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub protocol: String,
    pub checks: Vec<Check>,
    pub control_valid: bool,
    pub accepted: Vec<String>,
    pub rejected: Vec<String>,
}

fn rate(map: &BTreeMap<String, Proportion>, key: &str) -> Option<Proportion> {
    map.get(key).copied()
}

/// Lower bound of `a` strictly above the upper bound of every `others`.
fn separated_above(a: &Proportion, others: &[Proportion]) -> bool {
    others.iter().all(|o| a.ci95[0] > o.ci95[1])
}

/// Applies the G1 rules; `protocol` names the registered protocol that uses
/// them (g1-prereg-1, g1b-prereg-1).
pub fn decide(protocol: &str, inputs: &Inputs) -> Result<Verdict, String> {
    let need = |o: Option<Proportion>, what: &str| o.ok_or_else(|| format!("missing metric {what}"));
    let ngram_best_bpb = inputs
        .ngram
        .values()
        .map(|m| m.english_test.bits_per_byte)
        .fold(f64::INFINITY, f64::min);
    let ngram6 = inputs.ngram.get(&6).ok_or("missing order-6 n-gram baseline")?;
    let mut checks = Vec::new();

    // H1: every seed beats the better n-gram on bits per byte.
    let h1: Vec<String> = inputs
        .candidates
        .iter()
        .map(|(n, m)| format!("{n} {:.4}", m.english_test.bits_per_byte))
        .collect();
    let h1_pass = inputs.candidates.iter().all(|(_, m)| m.english_test.bits_per_byte < ngram_best_bpb);
    checks.push(Check {
        name: "H1".into(),
        passed: h1_pass,
        detail: format!("bits/byte {} vs best n-gram {ngram_best_bpb:.4}", h1.join(", ")),
    });

    // H2: per attractor condition, >= 2 of 3 seeds separated above n-gram 6.
    let mut h2_pass = true;
    let mut h2_detail = Vec::new();
    for cond in ATTRACTOR_CONDITIONS {
        let base = need(rate(&ngram6.agreement, cond), cond)?;
        let mut wins = 0;
        for (_, m) in &inputs.candidates {
            if separated_above(&need(rate(&m.agreement, cond), cond)?, &[base]) {
                wins += 1;
            }
        }
        h2_pass &= wins >= 2;
        h2_detail.push(format!("{cond}: {wins}/{} seeds above n-gram-6 {:.3}", inputs.candidates.len(), base.rate));
    }
    checks.push(Check { name: "H2".into(), passed: h2_pass, detail: h2_detail.join("; ") });

    // H3: per family, >= 2 of 3 seeds separated above majority and control.
    let mut h3_pass = true;
    let mut h3_detail = Vec::new();
    for fam in FAMILIES {
        let maj = need(rate(&inputs.majority_iid, fam), fam)?;
        let ctl = need(rate(&inputs.control.reasoning_iid, fam), fam)?;
        let mut wins = 0;
        for (_, m) in &inputs.candidates {
            if separated_above(&need(rate(&m.reasoning_iid, fam), fam)?, &[maj, ctl]) {
                wins += 1;
            }
        }
        h3_pass &= wins >= 2;
        h3_detail.push(format!(
            "{fam}: {wins}/{} seeds above majority {:.3} and control {:.3}",
            inputs.candidates.len(),
            maj.rate,
            ctl.rate
        ));
    }
    checks.push(Check { name: "H3".into(), passed: h3_pass, detail: h3_detail.join("; ") });

    // Control validity: control - majority <= margin on every family.
    let mut control_valid = true;
    let mut cv_detail = Vec::new();
    for fam in FAMILIES {
        let maj = need(rate(&inputs.majority_iid, fam), fam)?;
        let ctl = need(rate(&inputs.control.reasoning_iid, fam), fam)?;
        let excess = ctl.rate - maj.rate;
        control_valid &= excess <= CONTROL_MARGIN;
        cv_detail.push(format!("{fam}: control {:.3} - majority {:.3} = {excess:+.3}", ctl.rate, maj.rate));
    }
    checks.push(Check { name: "control_validity".into(), passed: control_valid, detail: cv_detail.join("; ") });

    let (mut accepted, mut rejected) = (Vec::new(), Vec::new());
    for c in checks.iter().filter(|c| c.name.starts_with('H')) {
        if c.passed && control_valid {
            accepted.push(c.name.clone());
        } else {
            rejected.push(c.name.clone());
        }
    }
    Ok(Verdict { protocol: protocol.to_owned(), checks, control_valid, accepted, rejected })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::scoring::LanguageMetrics;

    fn metrics(bpb: f64, agree: u64, reason: u64, n: u64) -> Metrics {
        let p = |k| Proportion::new(k, n);
        let fams = |k| FAMILIES.iter().map(|f| (f.to_string(), p(k))).collect();
        Metrics {
            english_test: LanguageMetrics { documents: 1, bytes: 1, bits_per_byte: bpb },
            agreement: ATTRACTOR_CONDITIONS.iter().map(|c| (c.to_string(), p(agree))).collect(),
            reasoning_iid: fams(reason),
            reasoning_ood: fams(0),
        }
    }

    fn inputs(cand_agree: u64, control_reason: u64) -> Inputs {
        Inputs {
            candidates: (1..=3).map(|s| (format!("seed{s}"), metrics(1.0, cand_agree, 900, 1000))).collect(),
            control: metrics(1.0, 500, control_reason, 1000),
            ngram: BTreeMap::from([(3, metrics(2.0, 500, 0, 1000)), (6, metrics(1.5, 520, 0, 1000))]),
            majority_iid: FAMILIES.iter().map(|f| (f.to_string(), Proportion::new(100, 1000))).collect(),
        }
    }

    #[test]
    fn rules_accept_clear_wins_and_reject_ties() {
        let v = decide("g1-prereg-1", &inputs(900, 110)).unwrap();
        assert!(v.control_valid);
        assert_eq!(v.accepted, ["H1", "H2", "H3"]);
        // Candidate agreement indistinguishable from the n-gram: H2 fails.
        let v = decide("g1-prereg-1", &inputs(530, 110)).unwrap();
        assert_eq!(v.rejected, ["H2"]);
        // A control far above majority invalidates every hypothesis.
        let v = decide("g1-prereg-1", &inputs(900, 400)).unwrap();
        assert!(!v.control_valid);
        assert!(v.accepted.is_empty());
    }
}
