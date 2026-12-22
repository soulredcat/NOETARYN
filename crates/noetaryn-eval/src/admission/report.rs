// SPDX-License-Identifier: Apache-2.0
//! A1's metrics and decision rule (docs/experiments/A1.md, "Metrics" and
//! "Decision rule"), unchanged for the Exit Gate: false rejection on natural documents, detection per
//! set with Wilson 95% intervals, macro detection, and the four criteria.

use std::collections::BTreeMap;

use noetaryn_admission::Verdict;
use serde::Serialize;
use serde_json::{json, Value};

use super::arms::Outcome;

pub(super) const ARMS: [&str; 3] = ["en_v1", "alternative", "engine"];
/// The seven scored sets of defective items, after the natural documents.
pub(super) const SETS: [&str; 7] = [
    "non_english", "d1_word_salad", "d2_repetition", "d3_fragment_list", "d4_character_noise", "d5_claim_conflict", "d6_abridged_reordering",
];

#[derive(Debug, Default, Serialize)]
struct Tally {
    items: u64,
    not_approved: u64,
    quarantined: u64,
    reasons: BTreeMap<String, u64>,
}

#[derive(Debug, Default)]
pub(super) struct Scores {
    tallies: BTreeMap<(&'static str, usize), Tally>,
}

fn wilson(k: u64, n: u64) -> [f64; 2] {
    if n == 0 {
        return [0.0, 1.0];
    }
    let (z, n, p) = (1.959_963_984_540_054, n as f64, k as f64 / n as f64);
    let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
    [(centre - half).max(0.0), (centre + half).min(1.0)]
}

impl Scores {
    pub fn add(&mut self, class: &'static str, outcomes: &[Outcome; 3]) {
        for (arm, outcome) in outcomes.iter().enumerate() {
            let tally = self.tallies.entry((class, arm)).or_default();
            tally.items += 1;
            tally.not_approved += u64::from(outcome.verdict != Verdict::Approved);
            tally.quarantined += u64::from(outcome.verdict == Verdict::Quarantined);
            outcome.reasons.iter().for_each(|r| *tally.reasons.entry(r.clone()).or_default() += 1);
        }
    }

    fn rate(&self, class: &str, arm: usize) -> f64 {
        self.tallies.get(&(class, arm)).map_or(0.0, |t| t.not_approved as f64 / t.items.max(1) as f64)
    }

    fn summary(&self, class: &str, arm: usize) -> Value {
        let Some(t) = self.tallies.get(&(class, arm)) else { return Value::Null };
        json!({"items": t.items, "not_approved": t.not_approved, "rate": self.rate(class, arm),
            "wilson95": wilson(t.not_approved, t.items), "quarantined": t.quarantined, "reasons": t.reasons})
    }

    /// The per-arm results and the decision of the pre-registered rule.
    pub fn report(&self) -> Value {
        let frr = |arm| self.rate("natural", arm);
        let macro_detection = |arm| SETS.iter().map(|s| self.rate(s, arm)).sum::<f64>() / SETS.len() as f64;
        let (en, alt, eng) = (0, 1, 2);
        let criteria = json!({
            "1_frr_at_most_5_percent": frr(eng) <= 0.05,
            "2_no_set_below_en_v1_minus_2_points": SETS.iter().all(|s| self.rate(s, eng) >= self.rate(s, en) - 0.02),
            "3_macro_beats_en_v1_by_20_points": macro_detection(eng) - macro_detection(en) >= 0.20,
            "4_macro_beats_alternative_by_5_points_at_matched_frr":
                macro_detection(eng) - macro_detection(alt) >= 0.05 && frr(eng) <= frr(alt) + 0.01,
        });
        let passed = criteria.as_object().expect("an object").values().all(|v| v == &Value::Bool(true));
        let arms: BTreeMap<&str, Value> = ARMS.iter().enumerate().map(|(arm, name)| {
            let sets: BTreeMap<&str, Value> = ["natural", "anchor"].iter().chain(&SETS).map(|s| (*s, self.summary(s, arm))).collect();
            (*name, json!({"false_rejection_rate": frr(arm), "macro_detection": macro_detection(arm), "sets": sets}))
        }).collect();
        json!({"arms": arms, "criteria": criteria, "passed": passed})
    }
}
