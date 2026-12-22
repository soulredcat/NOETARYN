// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::collections::HashSet;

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
        chain_answer_queries: false,
        chain_extra_queries: 0,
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
    let mut g = Grammar::new(&mut rng);
    let (good, bad) = g.agreement_pair(AgreementCondition::PrepositionalAttractor);
    assert_ne!(good, bad);
    assert_eq!(good.split(' ').count(), bad.split(' ').count());
}

/// SHA-256 of every split a configuration generates.
fn corpus_digest(c: &Corpus) -> String {
    let parts = (&c.english_train, &c.english_valid, &c.english_test, &c.reasoning_train, &c.reasoning_test, &c.reasoning_ood, &c.agreement);
    noetaryn_store::Digest::of(&serde_json::to_vec(&parts).unwrap()).to_hex()
}

/// Registered experiments regenerate their data byte for byte (AGENTS.md
/// section 4): the generators' outputs are pinned.
#[test]
fn generated_corpora_are_pinned() {
    let trace = SynthConfig { chain_answer_trace: true, chain_extra_queries: 2, add_answer_lsd_first: true, ..small() };
    assert_eq!(corpus_digest(&Corpus::generate(&small(), &SEEDS)), "0cf87e74a13e71919c6ffe0acbba0c8fe9a2845cf75b0b8ae154df33300b7d9b");
    assert_eq!(corpus_digest(&Corpus::generate(&trace, &SEEDS)), "45f8d161ec898eb89087b8a44b18824865e2d1dba43605ca02e8a22c1f50d07f");
}

#[test]
fn harder_agreement_conditions_hold_their_structure() {
    use AgreementCondition::*;
    for c in [Simple, PrepositionalAttractor, RelativeClauseAttractor, NestedAttractors, LongDistance, UnseenNouns] {
        assert_eq!(serde_json::to_value(c).unwrap(), c.name());
    }
    let forms = |nouns: &[Noun]| -> HashSet<&'static str> { nouns.iter().flat_map(|n| [n.sg, n.pl]).collect() };
    let (seen, unseen) = (forms(NOUNS), forms(UNSEEN_NOUNS));
    assert!(seen.is_disjoint(&unseen));
    let plural: HashSet<&str> = NOUNS.iter().chain(UNSEEN_NOUNS).map(|n| n.pl).collect();
    let mut rng = Rng::new(17);
    for _ in 0..300 {
        for c in [NestedAttractors, LongDistance, UnseenNouns] {
            let (good, bad) = agreement_pair(&mut rng, c);
            let (g, b): (Vec<&str>, Vec<&str>) = (good.split(' ').collect(), bad.split(' ').collect());
            let differ: Vec<usize> = (0..g.len().min(b.len())).filter(|&i| g[i] != b[i]).collect();
            assert!(g.len() == b.len() && differ.len() == 1, "only the main verb differs: {good} / {bad}");
            let before = &g[..differ[0]];
            let nouns: Vec<&str> = before.iter().copied().filter(|w| seen.contains(w) || unseen.contains(w)).collect();
            let prepositions = before.iter().filter(|w| PREPOSITIONS.contains(w)).count();
            let expected = match c {
                NestedAttractors => (3, 2, false),
                LongDistance => (3, 1, true),
                _ => (2, 1, false),
            };
            assert_eq!((nouns.len(), prepositions, before.contains(&"that")), expected, "{good}");
            assert!(nouns[1..].iter().all(|n| plural.contains(n) != plural.contains(&nouns[0])), "attractors of the opposite number: {good}");
            assert_eq!(c == UnseenNouns, nouns.iter().all(|n| unseen.contains(n)), "{good}");
        }
    }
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
fn chain_queries_restate_every_step() {
    assert_eq!(chain_queries("chain:c=a;a=7;x=4;b=c;y=x;?b=").as_deref(), Some("c;?c:a;?a:7"));
    assert_eq!(chain_queries("chain:a=3;?a=").as_deref(), Some("3"));
    assert_eq!(chain_queries("chain:a=b;b=a;?a="), None, "cycle");
    let mut rng = Rng::new(6);
    for hops in 1..=MAX_CHAIN_HOPS {
        let d = Difficulty { reverse_length: [3, 3], add_digits: [1, 1], chain_hops: [hops, hops] };
        let e = example_at(&mut rng, Family::Chain, &d);
        let queries = chain_queries(&e.prompt).unwrap();
        assert_eq!(queries.rsplit(':').next(), Some(e.answer.as_str()));
        assert_eq!(queries.matches(";?").count() as u64, hops);
        assert_eq!(queries.len() as u64, 1 + 5 * hops);
    }
}

#[test]
fn configured_chain_answers_use_one_format() {
    let queries = SynthConfig { chain_answer_queries: true, ..small() };
    assert!(queries.validate().is_ok());
    assert!(SynthConfig { chain_answer_trace: true, ..queries }.validate().is_err());
    let corpus = Corpus::generate(&queries, &SEEDS);
    for e in corpus.reasoning_train.iter().chain(&corpus.reasoning_ood).filter(|e| e.family == Family::Chain) {
        assert_eq!(chain_queries(&e.prompt).as_deref(), Some(e.answer.as_str()));
    }
    let record = serde_json::to_value(small()).unwrap();
    assert!(record.get("chain_answer_queries").is_none(), "earlier records regenerate byte for byte");
}

#[test]
fn training_items_can_query_several_chains() {
    let mut rng = Rng::new(11);
    let e = chains_with(&mut rng, &[2, 1, 3], &[2]).unwrap();
    let trace = chain_trace(&e.prompt).unwrap();
    let parts: Vec<&str> = trace.split(';').collect();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts.iter().map(|p| p.rsplit(',').next().unwrap()).collect::<Vec<_>>().join(";"), e.answer);
    assert_eq!(parts.iter().map(|p| p.split(',').count()).collect::<Vec<_>>(), [3, 2, 4]);
    assert!(semantic_key(&e.prompt).is_some());
    assert_eq!(chain_queries(&e.prompt), None, "restated queries take one chain");
    assert!(chains_with(&mut rng, &[3; 1 + MAX_EXTRA_QUERIES as usize], &[2]).is_some(), "the largest item fits");
    assert!(chains_with(&mut rng, &[3; 2 + MAX_EXTRA_QUERIES as usize], &[2]).is_none(), "26 letters");

    let config = SynthConfig { chain_answer_trace: true, chain_extra_queries: 2, ..small() };
    assert!(config.validate().is_ok());
    assert!(SynthConfig { chain_answer_trace: false, ..config }.validate().is_err());
    assert!(SynthConfig { chain_extra_queries: MAX_EXTRA_QUERIES + 1, ..config }.validate().is_err());
    let corpus = Corpus::generate(&config, &SEEDS);
    let mut counts = [0usize; 4];
    for e in corpus.reasoning_train.iter().filter(|e| e.family == Family::Chain) {
        assert_eq!(chain_trace(&e.prompt).as_deref(), Some(e.answer.as_str()));
        counts[e.answer.split(';').count()] += 1;
    }
    assert!(counts[1] > 0 && counts[2] > 0 && counts[3] > 0, "{counts:?}");
    for e in corpus.reasoning_test.iter().chain(&corpus.reasoning_ood).filter(|e| e.family == Family::Chain) {
        assert!(!e.answer.contains(';'), "held-out items query one chain");
    }
    assert_eq!(corpus.audit.collisions, 0);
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

#[test]
fn chain_letter_budget_and_invalid_bindings() {
    let mut rng = Rng::new(37);
    for (hops, others) in [(0, &[1][..]), (1, &[0]), (24, &[2]), (usize::MAX, &[]), (1, &[usize::MAX])] {
        assert!(chain_with(&mut rng, hops, others).is_none());
    }
    for (hops, others) in [(25, &[][..]), (2, &[3, 1, 19]), (1, &[24])] {
        let e = chain_with(&mut rng, hops, others).unwrap();
        assert_eq!(resolve_chain(&e.prompt), e.answer);
        assert_eq!(chain_trace(&e.prompt).unwrap().matches(',').count(), hops);
    }
    for bad in ["chain:a=;?a=", "chain:a=3;a=4;?a=", "chain:a==;?a="] {
        assert_eq!(chain_queries(bad), None);
    }
}

#[test]
fn biographies_state_every_attribute_once() {
    let mut rng = Rng::stream(3, "bio");
    let world = bio_world(&mut rng);
    assert_eq!((world.cities.len(), world.universities.len(), world.majors.len(), world.employers.len()), (200, 300, 100, 263));
    let mut taken = std::collections::BTreeSet::new();
    let block = people(&mut rng, &world, 500, &mut taken);
    let next = people(&mut rng, &world, 500, &mut taken);
    let names: HashSet<String> = block.iter().chain(&next).map(Person::name).collect();
    assert_eq!(names.len(), 1000, "full names are unique across blocks");
    for (i, p) in block.iter().enumerate() {
        let wording = Wording { held_out: i % 2 == 1, shuffled: i % 3 == 0, full_name: i % 4 == 0 };
        let bio = biography(&mut rng, &world, p, wording);
        assert_eq!(bio.matches(". ").count() + 1, ATTRIBUTES.len(), "{bio}");
        assert!(bio.is_ascii());
        for a in ATTRIBUTES {
            assert!(bio.contains(&p.value(&world, a)), "{a:?}: {bio}");
            let (q, answer) = question(&mut rng, &world, p, a, wording.held_out);
            assert!(q.contains(&p.name()) && q.ends_with('?') && answer == p.value(&world, a));
        }
        assert_eq!(bio.matches(&p.name()).count() == ATTRIBUTES.len(), wording.full_name || p.first == p.last, "{bio}");
    }
}

#[test]
fn biography_wordings_split_into_train_and_held_out() {
    let mut rng = Rng::stream(4, "bio-wording");
    let world = bio_world(&mut rng);
    let p = people(&mut rng, &world, 1, &mut std::collections::BTreeSet::new()).remove(0);
    let collect = |rng: &mut Rng, held_out| -> HashSet<String> {
        (0..200).map(|_| biography(rng, &world, &p, Wording { held_out, shuffled: false, full_name: true }).split(". ").next().unwrap().to_string()).collect()
    };
    let (train, held) = (collect(&mut rng, false), collect(&mut rng, true));
    assert_eq!((train.len(), held.len()), (2, 2));
    assert!(train.is_disjoint(&held));
    let again = bio_world(&mut Rng::stream(4, "bio-wording"));
    assert_eq!(again, world);
}

#[test]
fn plasticity_tasks_are_permutations_of_the_base() {
    for shift in [Shift::InputPermuted, Shift::LabelPermuted] {
        let stream = PlasticityStream::new(9, shift, 512, 16);
        let base = stream.task(0);
        assert!(base.iter().all(|&l| l < 16));
        let counts = |m: &[u32]| {
            let mut c = [0u32; 16];
            m.iter().for_each(|&l| c[l as usize] += 1);
            let mut c = c.to_vec();
            c.sort();
            c
        };
        let base_counts = counts(&base);
        let mut agreements = 0.0;
        for task in 1..=300 {
            let m = stream.task(task);
            assert_eq!(counts(&m), base_counts, "a task re-maps the base without changing label frequencies");
            agreements += m.iter().zip(&base).filter(|(a, b)| a == b).count() as f64 / base.len() as f64;
        }
        // A task agrees with the base about as often as chance allows.
        let mean = agreements / 300.0;
        assert!(mean < 0.15, "{shift:?}: {mean}");
        assert_eq!(stream.task(57), PlasticityStream::new(9, shift, 512, 16).task(57));
    }
    assert_eq!(plasticity_line(7, 3), "k7=l3\n");
}
