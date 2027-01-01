// SPDX-License-Identifier: Apache-2.0
//! The subject tree's validation and identity, category names, the
//! assignment of categories to subjects, page labels, hashed features, the
//! linear placer and the certified threshold.

use noetaryn_random::SplitMix64;
use noetaryn_store::Digest;

use crate::certify::binomial_cdf;
use crate::features::features;
use crate::{assign, category_name, certify, label, placement, Calibrated, CertifiedGroup, Features, Graph, Group, Label, LabelRule, Linear, LinearConfig};
use crate::{Placement, PlacementPolicy, Subject, SubjectTree, POLICY_FORMAT, UNPLACED};

fn subject(id: &str, parent: Option<&str>, categories: &[&str]) -> Subject {
    Subject { id: id.into(), parent: parent.map(Into::into), categories: categories.iter().map(|&c| c.into()).collect() }
}

/// Fields `a` and `b`, and `a1` below `a`, with two hops and a two-thirds majority.
fn small() -> SubjectTree {
    SubjectTree {
        format: crate::FORMAT.into(),
        id: "test-1".into(),
        rule: LabelRule { hops: 2, majority: [2, 3] },
        subjects: vec![subject("a", None, &["Alpha"]), subject("b", None, &["Beta"]), subject("a1", Some("a"), &["Alpha one"])],
    }
}

/// Category pages as (name, parents), in the given order.
fn graph(pages: &[(&str, &[&str])]) -> Graph {
    let mut g = Graph::default();
    for (name, parents) in pages {
        g.category(name, &parents.iter().map(|&p| p.to_string()).collect::<Vec<_>>()).unwrap();
    }
    g
}

const PAGES: &[(&str, &[&str])] = &[
    ("Alpha", &["Deep"]),
    ("Beta", &[]),
    ("Alpha one", &["Alpha"]),
    ("Deep", &["Alpha one"]),
    ("Shared", &["Alpha", "Beta"]),
    ("On a path", &["Alpha", "Alpha one"]),
    ("B one", &["Beta"]),
    ("B two", &["B one"]),
    ("B three", &["B two"]),
];

#[test]
fn subject_tree_1_is_valid_canonical_and_pinned() {
    let tree = SubjectTree::subjects1();
    let h = tree.hierarchy().unwrap();
    assert_eq!((tree.subjects.len(), h.fields.len(), h.depth.iter().max()), (108, 14, Some(&3)));
    let bytes = tree.canonical_bytes().unwrap();
    assert_eq!(SubjectTree::parse(&bytes).unwrap(), tree);
    assert!(SubjectTree::parse(serde_json::to_string_pretty(&tree).unwrap().as_bytes()).is_err(), "canonical bytes only");
    assert_eq!(tree.digest().unwrap().to_hex(), "3417b427a3dec92c1f2a938024a5a8d0ab32ce3e938170301f93a873d2c84f9a");
    let n = tree.subjects.iter().position(|s| s.id == "linear_algebra").unwrap();
    assert_eq!(tree.path(&h, n), ["mathematics", "algebra", "linear_algebra"]);
}

#[test]
fn trees_refuse_malformed_subjects_and_rules() {
    assert!(small().hierarchy().is_ok());
    let edits: [fn(&mut SubjectTree); 13] = [
        |t| t.format = "noetaryn.subjects/0".into(),
        |t| t.id = "Test".into(),
        |t| t.rule.hops = 0,
        |t| t.rule.majority = [1, 2],
        |t| t.rule.majority = [3, 2],
        |t| t.subjects[1].id = "a".into(),
        |t| t.subjects[1].id = "unplaced".into(),
        |t| t.subjects.swap(0, 2),
        |t| t.subjects[2].parent = Some("a1".into()),
        |t| t.subjects[1].categories[0] = "beta".into(),
        |t| t.subjects[1].categories[0] = "Alpha".into(),
        |t| t.subjects[1].categories.clear(),
        |t| t.subjects.clear(),
    ];
    for (n, edit) in edits.iter().enumerate() {
        let mut tree = small();
        edit(&mut tree);
        assert!(tree.hierarchy().is_err(), "edit {n} was accepted");
    }
}

#[test]
fn category_names_take_the_normal_form_of_mediawiki_titles() {
    assert_eq!(category_name("quantum_mechanics").as_deref(), Some("Quantum mechanics"));
    assert_eq!(category_name("  Quantum \t mechanics ").as_deref(), Some("Quantum mechanics"));
    assert_eq!(category_name("ébène").as_deref(), Some("Ébène"));
    for invalid in ["", " _ ", "a|b", "a#b", "[[a]]", &"a".repeat(256)] {
        assert_eq!(category_name(invalid), None, "{invalid:?}");
    }
}

#[test]
fn categories_take_the_nearest_subject_and_ties_across_branches_stay_unassigned() {
    let tree = small();
    let h = tree.hierarchy().unwrap();
    let g = graph(PAGES);
    let a = assign(&tree, &h, &g).unwrap();
    let of = |name: &str| g.number(name).and_then(|c| a.get(c)).map(|x| (tree.subjects[x.subject].id.as_str(), x.hops));
    assert_eq!(of("Alpha"), Some(("a", 0)));
    assert_eq!(of("Alpha one"), Some(("a1", 0)));
    assert_eq!(of("Deep"), Some(("a1", 1)), "nearer to a1 than to a, through a cycle");
    assert_eq!(of("On a path"), Some(("a1", 1)), "equal steps on one path: the deeper subject");
    assert_eq!(of("Shared"), None, "equal steps on two branches");
    assert_eq!((of("B two"), of("B three")), (Some(("b", 2)), None), "within the rule's hops only");
    assert_eq!(a.ambiguous, 1);
    let mut reversed = PAGES.to_vec();
    reversed.reverse();
    let g2 = graph(&reversed);
    let a2 = assign(&tree, &h, &g2).unwrap();
    let named = |g: &Graph, a: &crate::Assignment| {
        let mut v: Vec<_> = a.iter().map(|(c, x)| (g.name(c).to_owned(), x)).collect();
        v.sort_by(|x, y| x.0.cmp(&y.0));
        v
    };
    assert_eq!(named(&g, &a), named(&g2, &a2), "the order of the dump does not matter");
    let mut missing = graph(&PAGES[1..]);
    missing.intern("Alpha").unwrap();
    assert!(assign(&tree, &h, &missing).is_err(), "a root category without a page");
}

#[test]
fn pages_take_the_deepest_subject_holding_the_majority() {
    let tree = small();
    let h = tree.hierarchy().unwrap();
    let mut g = graph(PAGES);
    let a = assign(&tree, &h, &g).unwrap();
    let mut page = |names: &[&str]| {
        let ids: Vec<u32> = names.iter().map(|n| g.intern(n).unwrap()).collect();
        match label(&tree.rule, &h, &a, &ids) {
            Label::Subject(n) => tree.subjects[n].id.clone(),
            other => format!("{other:?}"),
        }
    };
    assert_eq!(page(&["Alpha one", "Deep", "On a path"]), "a1");
    assert_eq!(page(&["Alpha one", "Alpha", "Beta"]), "a", "two thirds reach a, one third a1");
    assert_eq!(page(&["Alpha one", "Alpha one", "Beta"]), "Divided", "a category counts once");
    assert_eq!(page(&["Shared", "Alpha one"]), "a1", "unassigned categories do not vote");
    assert_eq!(page(&["Shared", "Unknown"]), "Unmapped");
    assert_eq!(page(&[]), "Unmapped");
}

#[test]
fn hashed_features_have_unit_length_keep_word_order_and_merge_numbers() {
    let x = features("The cat sat on the mat in 1990.", 1 << 10, 512);
    assert!((x.iter().map(|(_, v)| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(x.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(x, features("the CAT sat on the mat in 2024!", 1 << 10, 512));
    assert_ne!(x, features("the mat sat on the cat in 1990", 1 << 10, 512), "word pairs keep the order");
    assert_eq!(features("one two three", 1 << 10, 2), features("one two four", 1 << 10, 2), "only the first words");
    assert!(features(" ... ", 1 << 10, 512).is_empty());
}

/// Documents of the small tree in turn of gold subjects a, b and a1: half
/// their words come from the vocabularies of the gold subject and its
/// ancestors, the rest are common words.
fn corpus(seed: u64, n: usize) -> Vec<(String, usize)> {
    let vocab = [["alpha", "apple", "arch", "atom"], ["beta", "bread", "bone", "bell"], ["omega", "orbit", "oak", "onyx"]];
    let common = ["the", "of", "and", "is", "in", "on", "with", "a"];
    let ancestry: [&[usize]; 3] = [&[0], &[1], &[2, 0]];
    let mut r = SplitMix64::new(seed);
    let mut pick = |n: usize| (r.next_u64() % n as u64) as usize;
    (0..n)
        .map(|i| {
            let gold = i % 3;
            let words: Vec<&str> = (0..12)
                .map(|_| if pick(2) == 0 { vocab[ancestry[gold][pick(ancestry[gold].len())]][pick(4)] } else { common[pick(8)] })
                .collect();
            (words.join(" "), gold)
        })
        .collect()
}

#[test]
fn the_linear_placer_learns_where_to_descend_and_stop_whatever_the_threads() {
    let h = small().hierarchy().unwrap();
    let train = corpus(1, 900);
    let docs: Vec<(&str, usize)> = train.iter().map(|(t, g)| (t.as_str(), *g)).collect();
    let config = LinearConfig { features: Features::Hashed { buckets: 1 << 12, max_words: 64 }, epochs: 4, rate_per_million: 500_000, seed: 7 };
    let fit = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| Linear::fit(&h, config.clone(), &docs).unwrap());
    let placer = fit(1);
    assert_eq!(placer, fit(4), "the weights do not depend on the thread count");
    let test = corpus(2, 300);
    let right = test.iter().filter(|(t, gold)| placement(&placer.descend(&placer.config.features_of(t).unwrap()).unwrap(), 0) == Some(*gold)).count();
    assert!(right >= 285, "{right} of 300 placed at their gold subject");
    assert!(Linear::fit(&h, LinearConfig { features: Features::Hashed { buckets: 1000, max_words: 64 }, ..config.clone() }, &docs).is_err());
}

#[test]
fn binomial_tails_are_exact() {
    assert!((binomial_cdf(10, 0, 0.1) - 0.9f64.powi(10)).abs() < 1e-12);
    let two = 0.99f64.powi(100) + 100.0 * 0.01 * 0.99f64.powi(99) + 4950.0 * 1e-4 * 0.99f64.powi(98);
    assert!((binomial_cdf(100, 2, 0.01) - two).abs() < 1e-12);
    assert_eq!(binomial_cdf(5, 5, 0.3), 1.0);
    assert!(binomial_cdf(1_000_000, 0, 0.01) < 1e-300);
}

#[test]
fn placements_stop_at_the_first_step_below_the_threshold() {
    let path = [(0, 0.875), (2, 0.625)];
    assert_eq!([700, 900, 625, 0].map(|t| placement(&path, t)), [Some(0), None, Some(2), Some(2)]);
}

#[test]
fn the_certified_threshold_keeps_every_group_within_its_bound() {
    let h = small().hierarchy().unwrap();
    let (a, a1) = (0, 2);
    let right = |n: usize, groups: Vec<usize>| (0..n).map(move |_| Calibrated { gold: a1, path: vec![(a, 0.9375), (a1, 0.875)], groups: groups.clone() });
    let wrong = (0..30).map(|_| Calibrated { gold: a, path: vec![(a, 0.9375), (a1, 0.625)], groups: vec![0, 1] });
    let items: Vec<Calibrated> = right(800, vec![0]).chain(right(200, vec![0, 1])).chain(wrong).collect();
    let group = |name: &str, alpha_per_mille| Group { name: name.into(), alpha_per_mille };
    let all: Vec<Calibrated> = items.iter().map(|c| Calibrated { groups: vec![0], ..c.clone() }).collect();
    let strict = certify(&h, &all, &[group("all", 10)], 0.05).unwrap().unwrap();
    assert_eq!((strict.threshold_per_mille, strict.errors, strict.placed), (626, vec![0], 1030), "30 of 1030 wrong is above 1%");
    let lenient = certify(&h, &all, &[group("all", 50)], 0.05).unwrap().unwrap();
    assert_eq!((lenient.threshold_per_mille, lenient.errors), (0, vec![30]), "and well below 5%");
    let grouped = certify(&h, &items, &[group("all", 50), group("branch", 50)], 0.05).unwrap().unwrap();
    assert_eq!((grouped.threshold_per_mille, grouped.documents), (626, vec![1030, 230]), "30 of 230 in one group is above 5%");
    assert!(certify(&h, &all[..10], &[group("all", 10)], 0.05).unwrap().is_none(), "ten documents cannot certify 1%");
    assert!(certify(&h, &items, &[group("all", 10)], 0.05).is_err(), "an unknown group");
    assert!(certify(&h, &all, &[group("all", 0)], 0.05).is_err());
}

#[test]
fn stored_placers_and_policies_bind_only_what_they_name() {
    let tree = small();
    let h = tree.hierarchy().unwrap();
    let train = corpus(1, 300);
    let docs: Vec<(&str, usize)> = train.iter().map(|(t, g)| (t.as_str(), *g)).collect();
    let config = LinearConfig { features: Features::Hashed { buckets: 1 << 10, max_words: 64 }, epochs: 2, rate_per_million: 500_000, seed: 3 };
    let placer = Linear::fit(&h, config.clone(), &docs).unwrap();
    let bytes = placer.encode(&tree).unwrap();
    assert_eq!(Linear::decode(&bytes, &tree).unwrap(), placer);
    assert!(Linear::decode(&bytes[..bytes.len() - 1], &tree).is_err());
    let mut nan = bytes.clone();
    let end = nan.len();
    nan[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Linear::decode(&nan, &tree).is_err(), "weights are finite");
    let other = SubjectTree { id: "test-2".into(), ..tree.clone() };
    assert!(Linear::decode(&bytes, &other).is_err(), "trained on another tree");

    let group = CertifiedGroup { name: "all".into(), alpha_per_mille: 10, documents: 300, errors: 0 };
    let policy = PlacementPolicy {
        format: POLICY_FORMAT.into(), subjects: tree.id.clone(), subjects_sha256: tree.digest().unwrap(), placer_sha256: Digest::of(&bytes),
        config, kind: "wikipedia".into(), threshold_per_mille: 0, delta_per_million: 50_000, groups: vec![group], placed: 300,
    };
    assert_eq!(PlacementPolicy::parse(&policy.canonical_bytes().unwrap()).unwrap(), policy);
    let placement = Placement::new(policy.clone(), tree.clone(), &bytes).unwrap();
    let (text, gold) = &corpus(2, 3)[2];
    assert_eq!((*gold, placement.place("wikipedia", text).unwrap()), (2, vec!["a", "a1"]));
    assert_eq!(placement.place("dolly", text).unwrap(), [UNPLACED], "the certificate covers one source kind");
    let strict = Placement::new(PlacementPolicy { threshold_per_mille: 1000, ..policy.clone() }, tree.clone(), &bytes).unwrap();
    assert_eq!(strict.place("wikipedia", text).unwrap(), [UNPLACED]);
    assert!(Placement::new(policy.clone(), tree.clone(), &nan).is_err(), "another placer");
    assert!(Placement::new(policy.clone(), other, &bytes).is_err(), "another tree");
    assert!(PlacementPolicy { groups: vec![], ..policy }.canonical_bytes().is_err());
}

/// Dense features (the encoder arm) that carry the subject are placed and
/// certified like hashed ones.
#[test]
fn dense_features_are_placed_and_certified() {
    let h = small().hierarchy().unwrap();
    let mut random = noetaryn_random::SplitMix64::new(9);
    let mut noise = || (random.next_u64() % 1000) as f64 / 1000.0 - 0.5;
    let centers: Vec<Vec<f64>> = (0..h.parent.len()).map(|n| (0..16).map(|j| if j == n { 4.0 } else { 0.0 }).collect()).collect();
    let docs: Vec<(Vec<(u32, f32)>, usize)> = (0..600).map(|i| {
        let gold = i % h.parent.len();
        (crate::dense(&centers[gold].iter().map(|c| c + noise()).collect::<Vec<_>>()), gold)
    }).collect();
    let (train, calibration) = docs.split_at(400);
    let features = Features::Encoder { checkpoint_sha256: noetaryn_store::Digest::of(b"encoder"), width: 16, threshold_per_mille: 500 };
    let config = LinearConfig { features, epochs: 8, rate_per_million: 500_000, seed: 4 };
    let labeled: Vec<(&[(u32, f32)], usize)> = train.iter().map(|(x, g)| (x.as_slice(), *g)).collect();
    let placer = Linear::fit_features(&h, config.clone(), &labeled).unwrap();
    let items: Vec<Calibrated> = calibration.iter().map(|(x, g)| Calibrated { gold: *g, path: placer.descend(x).unwrap(), groups: vec![0] }).collect();
    let right = items.iter().filter(|c| placement(&c.path, 0) == Some(c.gold)).count();
    assert!(right * 100 >= items.len() * 95, "{right} of {}", items.len());
    let groups = [Group { name: "all".into(), alpha_per_mille: 50 }];
    assert!(certify(&h, &items, &groups, 0.05).unwrap().is_some());
    assert!(Linear::fit_features(&h, config, &[(&[(16, 1.0)][..], 0)]).is_err(), "a feature outside the width");
    assert_eq!(crate::dense(&[3.0, 4.0]), vec![(0, 0.6), (1, 0.8)]);
}
