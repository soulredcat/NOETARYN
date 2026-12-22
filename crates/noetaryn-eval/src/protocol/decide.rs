// SPDX-License-Identifier: Apache-2.0
//! Applying the rules to scored candidates: metric values, per-rule
//! results and the outcome.

use std::collections::BTreeMap;

use noetaryn_learn::evaluation::stats::Proportion;
use serde::{Deserialize, Serialize};

use crate::exam::ExamMetrics;

use super::*;

/// Value of a metric path in a candidate's results.
pub fn metric_value(metrics: &ExamMetrics, path: &str) -> Option<Value> {
    let parts: Vec<&str> = path.split('.').collect();
    match parts.as_slice() {
        ["english_test", "bits_per_byte"] => Some(Value::Scalar(metrics.english_test.bits_per_byte)),
        ["agreement", c] => metrics.agreement.get(*c).copied().map(Value::Proportion),
        ["reasoning", split, family] => metrics.reasoning.get(*split)?.get(*family).copied().map(Value::Proportion),
        ["working_state", condition, task] => metrics.working_state.get(*condition)?.get(*task).copied().map(Value::Proportion),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Proportion(Proportion),
    Scalar(f64),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleResult {
    pub id: String,
    pub purpose: Purpose,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub rules: Vec<RuleResult>,
    pub valid: bool,
    pub accepted: Vec<String>,
    pub rejected: Vec<String>,
}

fn proportions<M>(by_role: &BTreeMap<String, Vec<(String, M)>>, role: &str, metric: &str, value: &impl Fn(&M, &str) -> Option<Value>) -> Result<Vec<(String, Proportion)>, String> {
    by_role
        .get(role)
        .map(|c| c.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|(label, m)| match value(m, metric) {
            Some(Value::Proportion(p)) => Ok((label.clone(), p)),
            _ => Err(format!("{label}: no proportion {metric}")),
        })
        .collect()
}

fn scalars<M>(by_role: &BTreeMap<String, Vec<(String, M)>>, role: &str, metric: &str, value: &impl Fn(&M, &str) -> Option<Value>) -> Result<Vec<(String, f64)>, String> {
    by_role
        .get(role)
        .map(|c| c.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|(label, m)| match value(m, metric) {
            Some(Value::Scalar(v)) => Ok((label.clone(), v)),
            _ => Err(format!("{label}: no scalar {metric}")),
        })
        .collect()
}

/// Applies the protocol's rules to the scored candidates, grouped by role
/// (label, metrics), in submission order.
pub fn decide(protocol: &Protocol, by_role: &BTreeMap<String, Vec<(String, ExamMetrics)>>) -> Result<Outcome, String> {
    let slots = protocol.roles.iter().map(|(name, role)| (name.clone(), role.slots)).collect();
    decide_metrics(&slots, &protocol.rules, by_role, metric_value)
}

/// Applies the same pre-registered verdict rules to a metric source.
pub(crate) fn decide_metrics<M>(slots: &BTreeMap<String, u32>, rules: &[Rule], by_role: &BTreeMap<String, Vec<(String, M)>>, value: impl Fn(&M, &str) -> Option<Value>) -> Result<Outcome, String> {
    for (name, slots) in slots {
        let have = by_role.get(name).map_or(0, Vec::len);
        if have != *slots as usize {
            return Err(format!("role {name}: {have} of {slots} candidates scored"));
        }
    }
    let mut results = Vec::new();
    for rule in rules {
        let (passed, detail) = match rule {
            Rule::Exceeds { metric, candidates, reference, min_passing, .. } => {
                let mut bar = f64::NEG_INFINITY;
                for r in reference {
                    for (_, p) in proportions(by_role, r, metric, &value)? {
                        bar = bar.max(p.ci95[1]);
                    }
                }
                let cands = proportions(by_role, candidates, metric, &value)?;
                let passing = cands.iter().filter(|(_, p)| p.ci95[0] > bar).count();
                let list: Vec<String> = cands.iter().map(|(l, p)| format!("{l} {:.4} [{:.4}, {:.4}]", p.rate, p.ci95[0], p.ci95[1])).collect();
                (
                    passing >= *min_passing as usize,
                    format!("{metric}: {passing}/{} {candidates} lower bounds above the highest {} upper bound {bar:.4} (need {min_passing}); {}", cands.len(), reference.join("+"), list.join(", ")),
                )
            }
            Rule::AtMost { metric, candidates, threshold, .. } => {
                let cands = proportions(by_role, candidates, metric, &value)?;
                let worst = cands.iter().map(|(_, p)| p.rate).fold(f64::NEG_INFINITY, f64::max);
                (cands.iter().all(|(_, p)| p.rate <= *threshold), format!("{metric}: highest {candidates} rate {worst:.4} (limit {threshold:.4})"))
            }
            Rule::AtLeast { metric, candidates, threshold, .. } => {
                let cands = proportions(by_role, candidates, metric, &value)?;
                let lowest = cands.iter().map(|(_, p)| p.rate).fold(f64::INFINITY, f64::min);
                (cands.iter().all(|(_, p)| p.rate >= *threshold), format!("{metric}: lowest {candidates} rate {lowest:.4} (floor {threshold:.4})"))
            }
            Rule::NotWorse { metric, candidates, reference, margin, min_passing, .. } => {
                let mut best = f64::INFINITY;
                for r in reference {
                    for (_, v) in scalars(by_role, r, metric, &value)? {
                        best = best.min(v);
                    }
                }
                let cands = scalars(by_role, candidates, metric, &value)?;
                let passing = cands.iter().filter(|(_, v)| *v <= best + margin).count();
                let list: Vec<String> = cands.iter().map(|(l, v)| format!("{l} {v:.4}")).collect();
                (
                    passing >= *min_passing as usize,
                    format!("{metric}: {passing}/{} {candidates} at most {} best {best:.4} + {margin} (need {min_passing}); {}", cands.len(), reference.join("+"), list.join(", ")),
                )
            }
        };
        results.push(RuleResult { id: rule.id().to_owned(), purpose: rule.purpose(), passed, detail });
    }
    let valid = results.iter().filter(|r| r.purpose == Purpose::Validity).all(|r| r.passed);
    let hyps = results.iter().filter(|r| r.purpose == Purpose::Hypothesis);
    let accepted = if valid { hyps.clone().filter(|r| r.passed).map(|r| r.id.clone()).collect() } else { Vec::new() };
    let rejected = hyps.filter(|r| !valid || !r.passed).map(|r| r.id.clone()).collect();
    Ok(Outcome { rules: results, valid, accepted, rejected })
}
