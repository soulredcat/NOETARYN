// SPDX-License-Identifier: Apache-2.0
//! Generated checks of A1's defect classes, Gopher rules, `en-v1` baseline
//! and decision rule.

use noetaryn_admission::{sentences, Verdict};

use super::arms::Outcome;
use super::defects::{abridged, conflict, fragments, noise, repetition, salad, Rng};
use super::{baseline, gopher};
use super::report::{Scores, SETS};

const TEXT: &str = "The river rises in 1820 near the old mill. It flows north for 42 miles!\nThe town grew after 1901? Its bridge was rebuilt twice. A market opens each week. The chapel is older than the school.";

#[test]
fn defects_are_deterministic_and_keep_what_they_register() {
    let run = |f: fn(&str, &mut Rng) -> String| (f(TEXT, &mut Rng::new(7)), f(TEXT, &mut Rng::new(7)));
    for f in [salad, fragments, noise, conflict, abridged] {
        let (a, b) = run(f);
        assert_eq!(a, b);
    }
    let words = |t: &str| t.split_whitespace().count();
    let salad = salad(TEXT, &mut Rng::new(1));
    assert_eq!(words(&salad), words(TEXT));
    assert_eq!(salad.lines().count(), TEXT.lines().count());
    assert_eq!(words(&repetition(TEXT)), words(TEXT));
    let fragments = fragments(TEXT, &mut Rng::new(1));
    assert!(fragments.lines().all(|l| (1..=3).contains(&words(l)) && l.chars().all(|c| c.is_alphanumeric() || c == ' ')));
    let conflict = conflict(TEXT, &mut Rng::new(1));
    assert_eq!(sentences(&conflict).len(), 3);
    assert!(!conflict.contains("1820") && !conflict.contains("42 ") && !conflict.contains("1901"));
    assert_eq!(sentences(&abridged(TEXT, &mut Rng::new(1))).len(), sentences(TEXT).len() - 1);
    assert_eq!(noise(TEXT, &mut Rng::new(1)).chars().count(), TEXT.chars().count());
}

#[test]
fn gopher_rules_reject_repetition_and_accept_prose() {
    let prose = "The council met in the spring to discuss the harbor, which had silted up after a decade of storms. \
        Engineers proposed dredging the channel and building a breakwater of local granite with timber piles. \
        Merchants feared that the work would close the market for a season, and farmers asked for a new road. \
        After long debate the members approved a smaller plan that kept trade open while crews worked at night. \
        Records from that year show that the first ships returned before winter and that prices fell.";
    assert_eq!(gopher::reject(prose, false), None);
    assert_eq!(gopher::reject(&"the same words again and again ".repeat(30), false), Some("gopher_top_ngram"));
    assert_eq!(gopher::reject("too short", false), Some("gopher_words"));
    assert_eq!(gopher::reject("Why is the sky blue at noon?", true), Some("gopher_stop_words"));
}

#[test]
fn the_decision_rule_needs_every_criterion() {
    let outcome = |approved: bool| Outcome { verdict: if approved { Verdict::Approved } else { Verdict::Rejected }, reasons: vec![], signals: None };
    let mut scores = Scores::default();
    for i in 0..100 {
        scores.add("natural", &[outcome(true), outcome(i >= 3), outcome(i >= 3)]);
    }
    for set in SETS {
        for i in 0..100 {
            scores.add(set, &[outcome(i >= 30), outcome(i >= 70), outcome(i >= 95)]);
        }
    }
    let report = scores.report();
    assert_eq!(report["passed"], true, "{report}");
    let mut worse = Scores::default();
    for i in 0..100 {
        worse.add("natural", &[outcome(true), outcome(true), outcome(i >= 6)]);
    }
    assert_eq!(worse.report()["criteria"]["1_frr_at_most_5_percent"], false);
}

#[test]
fn the_en_v1_baseline_keeps_its_rules() {
    let prose = "The council met in the spring to discuss the harbor, which had silted up after a decade of storms. Engineers proposed dredging the channel and building a breakwater of local granite with timber piles, and the members approved it.";
    assert_eq!(baseline::reject(prose, false), None);
    assert_eq!(baseline::reject("Short text.", false), Some("short"));
    assert_eq!(baseline::reject("Die Stadt liegt am Fluss und hat eine alte Brücke aus Stein, die im Jahr gebaut wurde und heute noch steht weil man sie pflegt und schützt seit vielen langen Jahren ohne Pause in der Nacht.", false), Some("language"));
    assert_eq!(baseline::reject(&format!("{prose} Please enable JavaScript to continue."), false), Some("boilerplate"));
    assert_eq!(baseline::reject("Why is the sky blue at noon?", true), None);
}
