// SPDX-License-Identifier: Apache-2.0
//! Generated checks of the policy identity, the reference model, the unit
//! signals, the claim index and memory admission.

use noetaryn_store::Digest;
use noetaryn_verify::time::Interval;

use crate::text::sentences;
use crate::*;

struct Rng(noetaryn_random::SplitMix64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0.next_u64()
    }
    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[(self.next() % items.len() as u64) as usize]
    }
}

const SYLLABLES: &[&str] = &["ka", "lo", "mi", "ren", "dor", "vel", "sa", "tor", "ni", "bel", "ar", "quin", "zo", "pe", "lu", "gan"];
const NOUNS: &[&str] = &["bridge", "council", "museum", "school", "harbor", "library", "railway", "theatre", "market", "chapel", "garden", "mill"];
const VERBS: &[&str] = &["built", "opened", "restored", "described", "founded", "visited", "named", "expanded", "closed", "moved"];
const ADJECTIVES: &[&str] = &["old", "large", "public", "northern", "small", "royal", "central", "local", "stone", "new"];

fn name(rng: &mut Rng) -> String {
    let mut s: String = (0..2 + rng.next() % 2).map(|_| rng.pick(SYLLABLES)).collect();
    s[..1].make_ascii_uppercase();
    s
}

fn sentence(rng: &mut Rng) -> String {
    let (a, b, c) = (name(rng), name(rng), name(rng));
    let (verb, adj, noun) = (rng.pick(VERBS), rng.pick(ADJECTIVES), rng.pick(NOUNS));
    let year = 1800 + rng.next() % 200;
    format!("{a} of {b} {verb} the {adj} {noun} near {c} in {year}.")
}

fn document(rng: &mut Rng) -> String {
    (0..8 + rng.next() % 5).map(|_| sentence(rng)).collect::<Vec<_>>().join(" ")
}

fn corpus(seed: u64, n: usize) -> Vec<String> {
    let mut rng = Rng(noetaryn_random::SplitMix64::new(seed));
    (0..n).map(|_| document(&mut rng)).collect()
}

fn reference(policy: &Policy) -> Reference {
    let texts = corpus(1, 500);
    let mut rng = Rng(noetaryn_random::SplitMix64::new(2));
    let sample: Vec<_> = texts.iter().map(|t| Sample { kind: Kind::Article, text: t, draw: rng.next() }).collect();
    let reference = Reference::fit(policy, &sample).unwrap();
    assert!((150..350).contains(&reference.calibration().documents[0]));
    reference
}

fn engine() -> Engine {
    let policy = Policy::uka2();
    let reference = reference(&policy);
    Engine::new(policy, reference).unwrap()
}

fn article(text: &str) -> Unit<'_> {
    Unit { kind: Kind::Article, text, origin: 0 }
}

#[test]
fn policy_identity_is_pinned_and_canonical() {
    let policy = Policy::uka2();
    let bytes = policy.canonical_bytes().unwrap();
    assert_eq!(Policy::parse(&bytes).unwrap(), policy);
    assert_eq!(policy.digest().unwrap().to_hex(), "f08528b98c3c8127f05a58a2dff2d625c75cfacdcf28cca07c4d5b5495dc3316");
    let mut spaced = bytes.clone();
    spaced.insert(1, b' ');
    assert!(Policy::parse(&spaced).is_err());
    let mut bad = policy.clone();
    bad.rules[0].signal = "length".into();
    assert!(bad.validate().is_err());
}

#[test]
fn reference_refits_identically_and_round_trips() {
    let policy = Policy::uka2();
    let (a, b) = (reference(&policy), reference(&policy));
    let bytes = a.encode().unwrap();
    assert_eq!(bytes, b.encode().unwrap());
    assert_eq!(Reference::decode(&bytes).unwrap(), a);
    assert!(Reference::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(Reference::decode(&[bytes.clone(), vec![0]].concat()).is_err());
    let mut other = policy.clone();
    other.id = "other".into();
    assert!(Engine::new(other, a).is_err());
}

#[test]
fn signals_are_finite_on_degenerate_input() {
    let engine = engine();
    let reference = reference(engine.policy());
    for text in ["", " \n\t ", "\u{0}\u{1}", "...!!!???", &"a".repeat(100_000), "数学は美しい。", &"x y ".repeat(5000)] {
        let s = Signals::measure(&reference, text, 3);
        for v in [s.coverage, s.gain, s.cross_entropy, s.structure, s.compression, s.repetition, s.information] {
            assert!(v.is_finite(), "{text:?}");
        }
    }
}

#[test]
fn natural_text_passes_and_each_defect_is_rejected() {
    let mut engine = engine();
    let natural = corpus(3, 40);
    let approved = natural.iter().filter(|t| engine.decide(&article(t)).unwrap().verdict == Verdict::Approved).count();
    assert!(approved >= 38, "approved {approved} of 40");
    let mut rng = Rng(noetaryn_random::SplitMix64::new(4));
    let source = document(&mut rng);
    let mut words: Vec<&str> = source.split(' ').collect();
    words.sort_by_key(|w| crate::text::word_hash(w));
    let salad = words.join(" ");
    let repeated = source.split(' ').take(12).collect::<Vec<_>>().join(" ").repeat(8);
    let fragments = source.split(' ').collect::<Vec<_>>().chunks(2).map(|c| c.join(" ")).collect::<Vec<_>>().join("\n");
    let foreign = (0..120).map(|_| name(&mut rng).to_lowercase()).collect::<Vec<_>>().join(" ");
    for (text, why) in [(&salad, "gain"), (&repeated, "repetition"), (&fragments, "structure"), (&foreign, "coverage")] {
        let decision = engine.decide(&article(text)).unwrap();
        assert_eq!(decision.verdict, Verdict::Rejected, "{why}");
        assert!(decision.reasons.iter().any(|r| r == why), "{why}: {:?}", decision.reasons);
    }
    assert!(engine.decide(&Unit { kind: Kind::Dialogue, text: &source, origin: 0 }).is_err());
}

#[test]
fn claims_quarantine_conflicts_and_reject_abridged_copies() {
    let mut engine = engine();
    let mut rng = Rng(noetaryn_random::SplitMix64::new(5));
    let anchor = document(&mut rng);
    let first = engine.decide(&article(&anchor)).unwrap();
    assert_eq!(first.verdict, Verdict::Approved);
    assert!(first.claims.claims >= 4);
    let conflict: String = anchor.replace("18", "17").replace("19", "16");
    let decision = engine.decide(&Unit { kind: Kind::Article, text: &conflict, origin: 1 }).unwrap();
    assert_eq!(decision.verdict, Verdict::Quarantined, "{decision:?}");
    let mut kept: Vec<&str> = sentences(&anchor).iter().map(|s| s.text).collect();
    kept.reverse();
    kept.truncate(kept.len() * 7 / 10);
    let abridged = kept.join(" ");
    let decision = engine.decide(&Unit { kind: Kind::Article, text: &abridged, origin: 1 }).unwrap();
    assert_eq!(decision.verdict, Verdict::Rejected);
    assert!(decision.reasons.iter().any(|r| r == "redundant"), "{:?}", decision.reasons);
    assert_eq!(decision.claims.first_match, Some(0));
    assert_eq!(decision.claims.supported, decision.claims.claims);
    assert_eq!(engine.admitted_claims(), first.claims.claims as usize);
}

#[test]
fn memory_claims_reject_duplicates_and_quarantine_conflicts() {
    let policy = Policy::uka2();
    let d = |s: &str| Digest::of(s.as_bytes());
    let claim = |object: &str, from: Option<u64>, until: Option<u64>| MemoryClaim {
        subject: d("s"), relation: d("r"), object: d(object), scope: d("scope"),
        validity: Interval::of_unix_ms(from, until).unwrap(), supersedes: None, form: ObjectForm::of(object),
    };
    let active = [KnownClaim { manifest: d("m1"), claim: claim("12 people", Some(0), Some(100)) }];
    let decide = |c: &MemoryClaim, text: &str| assess_memory(&policy, d("p"), text, c, &active);
    assert_eq!(decide(&claim("12 people", Some(50), None), "ok").duplicate_of, Some(d("m1")));
    assert_eq!(decide(&claim("12 people", Some(50), None), "ok").verdict, Verdict::Rejected);
    let conflict = decide(&claim("13 people", None, Some(10)), "ok");
    assert_eq!((conflict.verdict, conflict.conflicts_with), (Verdict::Quarantined, vec![d("m1")]));
    assert_eq!(decide(&claim("13 people", Some(100), None), "ok").verdict, Verdict::Approved);
    // Another object without the same numeric form is a distinct statement.
    assert_eq!(decide(&claim("13 houses", None, None), "ok").verdict, Verdict::Approved);
    assert_eq!(decide(&claim("a river", None, None), "ok").verdict, Verdict::Approved);
    assert_eq!(ObjectForm::of("a river"), None);
    let mut revision = claim("13 people", Some(0), None);
    revision.supersedes = Some(d("m1"));
    assert_eq!(decide(&revision, "ok").verdict, Verdict::Approved);
    assert_eq!(decide(&claim("c", Some(200), None), "As an AI language model").reasons, ["phrase"]);
}

#[test]
fn approved_units_receive_the_last_tier_whose_rules_and_those_before_they_pass() {
    let mut engine = engine();
    let names: Vec<String> = engine.policy().tiers.iter().map(|t| t.name.clone()).collect();
    assert_eq!(names, ["standard", "high", "top"]);
    let mut counts = [0; 3];
    for text in corpus(6, 200) {
        let decision = engine.decide(&article(&text)).unwrap();
        let measured = engine.tier(Kind::Article, &engine.measure(&text)).unwrap().to_owned();
        match decision.verdict {
            Verdict::Approved => {
                assert_eq!(decision.tier.as_ref(), Some(&measured), "a decision's tier is the measured one");
                counts[names.iter().position(|n| *n == measured).unwrap()] += 1;
            }
            _ => assert_eq!(decision.tier, None),
        }
    }
    assert!(counts.iter().all(|&n| n > 0), "every tier is reached: {counts:?}");

    // A tier counts only above every tier before it: the text reaches
    // `after` alone, but not behind `before`, which asks for a gain at or
    // above its largest and at or below its smallest calibration value.
    let text = corpus(7, 1).remove(0);
    let tier_of = |tiers: Vec<Tier>| {
        let mut policy = Policy::uka2();
        policy.tiers = tiers;
        let e = Engine::new(policy.clone(), reference(&policy)).unwrap();
        e.tier(Kind::Article, &e.measure(&text)).unwrap().to_owned()
    };
    let gain = |bound: &str, per_mille| Rule { signal: "gain".into(), bound: bound.into(), per_mille };
    let base = Tier { name: "base".into(), rules: vec![] };
    let after = Tier { name: "after".into(), rules: vec![gain("min", 0)] };
    let before = Tier { name: "before".into(), rules: vec![gain("min", 1000), gain("max", 0)] };
    assert_eq!(tier_of(vec![base.clone(), after.clone()]), "after");
    assert_eq!(tier_of(vec![base, before, after]), "base");
}

#[test]
fn policies_refuse_malformed_tiers() {
    let valid = Policy::uka2();
    let rule = valid.tiers[1].rules[0].clone();
    let edits: [fn(&mut Policy, &Rule); 6] = [
        |p, _| p.tiers.clear(),
        |p, r| p.tiers[0].rules.push(r.clone()),
        |p, _| p.tiers[1].rules.clear(),
        |p, _| p.tiers[2].name = "high".into(),
        |p, _| p.tiers[2].name = "Top".into(),
        |p, _| p.tiers[1].rules[0].signal = "length".into(),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut p = valid.clone();
        edit(&mut p, &rule);
        assert!(p.validate().is_err(), "edit {i} is refused");
    }
    let mut base_only = valid.clone();
    base_only.tiers.truncate(1);
    assert!(base_only.validate().is_ok(), "a policy may have its first tier only");
}
