// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::support::rng::Rng;

fn small() -> SynthConfig {
    SynthConfig {
        english_train_bytes: 200_000,
        english_valid_documents: 50,
        english_test_documents: 100,
        reasoning_train_per_family: 2_000,
        reasoning_test_per_family: 200,
        reasoning_ood_per_family: 100,
        agreement_pairs_per_condition: 100,
        add_answer_lsd_first: false,
        chain_answer_trace: false,
    }
}

const SEEDS: SplitSeeds = SplitSeeds { train: 11, valid: 12, test: 13 };

#[test]
fn generation_is_deterministic_and_split_clean() {
    let a = Corpus::generate(&small(), &SEEDS);
    let b = Corpus::generate(&small(), &SEEDS);
    assert_eq!(a, b);
    assert_eq!(a.audit.collisions, 0);
    assert_eq!(a.count_collisions(), 0);
    assert_eq!(a.reasoning_train.len(), 6_000);
    assert_eq!(a.reasoning_test.len(), 600);
    assert_eq!(a.agreement.len(), 300);
    assert!(a.english_train.iter().map(|d| d.len()).sum::<usize>() >= 190_000);
    let c = Corpus::generate(&small(), &SplitSeeds { test: 99, ..SEEDS });
    assert_eq!(a.english_train, c.english_train, "the test seed does not affect training data");
    assert_ne!(a.english_test, c.english_test);
}

#[test]
fn english_is_ascii_and_agrees() {
    let mut rng = Rng::new(5);
    for _ in 0..500 {
        let d = english_document(&mut rng);
        assert!(d.is_ascii() && d.ends_with('.'), "{d}");
        assert!(!d.contains(" a a") && !d.contains(" a o") && !d.contains("A a"), "article agreement: {d}");
    }
    let mut g = Grammar { rng: &mut rng };
    let (good, bad) = g.agreement_pair(AgreementCondition::PrepositionalAttractor);
    assert_ne!(good, bad);
    assert_eq!(good.split(' ').count(), bad.split(' ').count());
}

#[test]
fn reasoning_answers_are_correct() {
    let mut rng = Rng::new(3);
    for _ in 0..300 {
        let e = example(&mut rng, Family::Add, Band::InDistribution);
        let (a, b) = e.prompt.trim_start_matches("add:").trim_end_matches('=').split_once('+').unwrap();
        assert_eq!(e.answer, (a.parse::<u64>().unwrap() + b.parse::<u64>().unwrap()).to_string());
        let r = example(&mut rng, Family::Reverse, Band::OutOfDistribution);
        let s = r.prompt.trim_start_matches("rev:").trim_end_matches('=');
        assert!((9..=10).contains(&s.len()));
        assert_eq!(r.answer, s.chars().rev().collect::<String>());
        let c = example(&mut rng, Family::Chain, Band::InDistribution);
        assert_eq!(resolve_chain(&c.prompt), c.answer);
    }
}

/// Reference solver used to check generated chain answers.
fn resolve_chain(prompt: &str) -> String {
    let body = prompt.trim_start_matches("chain:");
    let (stmts, query) = body.split_once(";?").unwrap();
    let query = query.trim_end_matches('=');
    let map: std::collections::HashMap<&str, &str> = stmts.split(';').map(|s| s.split_once('=').unwrap()).collect();
    let mut cur = query;
    while let Some(next) = map.get(cur) {
        if next.parse::<u8>().is_ok() {
            return next.to_string();
        }
        cur = next;
    }
    panic!("unresolved chain {prompt}");
}

#[test]
fn control_preserves_answer_multiset() {
    let corpus = Corpus::generate(&small(), &SEEDS);
    let control = corpus.shuffled_answer_control(1);
    for family in Family::ALL {
        let mut a: Vec<&str> = corpus.reasoning_train.iter().filter(|e| e.family == family).map(|e| e.answer.as_str()).collect();
        let mut b: Vec<&str> = control.iter().filter(|e| e.family == family).map(|e| e.answer.as_str()).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }
    let changed = corpus.reasoning_train.iter().zip(&control).filter(|(x, y)| x.answer != y.answer).count();
    assert!(changed > corpus.reasoning_train.len() / 2);
}

#[test]
fn semantic_keys_identify_surface_variants() {
    assert_eq!(semantic_key("add:73+63="), semantic_key("add:63+73="));
    assert_eq!(semantic_key("add:73+63=").as_deref(), Some("add:63+73"));
    assert_ne!(semantic_key("add:73+63="), semantic_key("add:73+64="));
    assert_eq!(semantic_key("chain:a=7;b=a;?b="), semantic_key("chain:b=a;a=7;?b="));
    assert_ne!(semantic_key("chain:a=7;b=a;?b="), semantic_key("chain:a=7;b=a;?a="));
    assert_eq!(semantic_key("rev:abc=").as_deref(), Some("reverse:abc"));
    for bad in ["add:7+=", "add:7+8", "rev:aB=", "chain:a=7", "chain:;?a=", "hello"] {
        assert_eq!(semantic_key(bad), None, "{bad}");
    }
}

#[test]
fn chain_traces_follow_the_lookup_path() {
    assert_eq!(chain_trace("chain:c=a;a=7;x=4;b=c;y=x;?b=").as_deref(), Some("c,a,7"));
    assert_eq!(chain_trace("chain:a=3;?a=").as_deref(), Some("3"));
    assert_eq!(chain_trace("chain:a=b;b=a;?a="), None, "cycle");
    assert_eq!(chain_trace("chain:a=b;?a="), None, "unbound");
    let mut rng = Rng::new(5);
    for hops in 1..=MAX_CHAIN_HOPS {
        let d = Difficulty { reverse_length: [3, 3], add_digits: [1, 1], chain_hops: [hops, hops] };
        let e = example_at(&mut rng, Family::Chain, &d);
        let trace = chain_trace(&e.prompt).unwrap();
        assert_eq!(trace.rsplit(',').next(), Some(e.answer.as_str()));
        assert_eq!(trace.split(',').count() as u64, hops + 1);
        assert!(semantic_key(&e.prompt).is_some());
    }
}

#[test]
fn difficulty_ranges_are_checked_and_respected() {
    assert!(Band::InDistribution.difficulty().validate().is_ok());
    assert!(Band::OutOfDistribution.difficulty().validate().is_ok());
    let bad = Difficulty { reverse_length: [5, 4], add_digits: [1, 2], chain_hops: [1, 2] };
    assert!(bad.validate().is_err());
    let too_long = Difficulty { reverse_length: [3, 4], add_digits: [1, MAX_ADD_DIGITS + 1], chain_hops: [1, 2] };
    assert!(too_long.validate().is_err());
    let d = Difficulty { reverse_length: [11, 12], add_digits: [5, 6], chain_hops: [5, 6] };
    let mut rng = Rng::new(9);
    for _ in 0..200 {
        let r = example_at(&mut rng, Family::Reverse, &d);
        assert!((11..=12).contains(&r.answer.len()));
        let a = example_at(&mut rng, Family::Add, &d);
        let (x, y) = a.prompt[4..a.prompt.len() - 1].split_once('+').unwrap();
        assert!((5..=6).contains(&x.len()) && (5..=6).contains(&y.len()));
        assert_eq!(a.answer, (x.parse::<u64>().unwrap() + y.parse::<u64>().unwrap()).to_string());
    }
}
