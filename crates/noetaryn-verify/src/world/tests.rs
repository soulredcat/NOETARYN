// SPDX-License-Identifier: Apache-2.0
//! The claim world: reproducible from its seed, labelled consistently with
//! its construction, covering every class it promises, and with disjoint
//! training and held-out wordings.

use super::*;
use crate::arith::replay;
use crate::rules::{certifies, Answer, World};
use crate::time::Standing;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn streams_reproduce_and_differ_by_label() {
    let draw = |label| (0..4).map(|_| Seeded::stream(9, label).next_u64()).collect::<Vec<_>>();
    assert_eq!(draw("train"), draw("train"));
    assert_ne!(Seeded::stream(9, "train").next_u64(), Seeded::stream(9, "exam").next_u64());
    let mut g = Seeded::new(1);
    assert!((0..1000).all(|_| g.below(7) < 7));
    assert!((0..1000).map(|_| g.range(-3, 3)).all(|x| (-3..=3).contains(&x)));
}

#[test]
fn arithmetic_items_are_true_exactly_when_unflawed() {
    let mut g = Seeded::stream(1, "arith-test");
    let mut seen = BTreeSet::new();
    for i in 0..3000 {
        let templates = if i % 2 == 0 { Templates::Train } else { Templates::HeldOut };
        let item = arith_item(&mut g, 1 + i % 5, templates);
        assert_eq!(item.truth, item.flaw == Flaw::None, "{item:?}");
        assert!(replay(&item.claim, &crate::arith::check(&item.claim)));
        assert_eq!(item.template < 2, templates == Templates::Train);
        seen.insert(format!("{:?}", item.flaw));
    }
    assert_eq!(seen.len(), 4, "{seen:?}");
    let again = arith_item(&mut Seeded::stream(4, "x"), 3, Templates::Train);
    assert_eq!(again, arith_item(&mut Seeded::stream(4, "x"), 3, Templates::Train));
}

#[test]
fn temporal_items_cover_every_standing() {
    let mut g = Seeded::stream(2, "time-test");
    let mut seen = BTreeSet::new();
    for i in 0..800 {
        let item = time_item(&mut g, if i % 2 == 0 { Templates::Train } else { Templates::HeldOut });
        let want = match item.standing {
            Standing::Contradiction => item.first.scope == item.second.scope && !item.same_holder && item.first.interval.overlaps(&item.second.interval),
            Standing::Succession { .. } => item.first.scope == item.second.scope && !item.first.interval.overlaps(&item.second.interval),
            Standing::DifferentContext => item.first.scope != item.second.scope,
            Standing::Agree => item.same_holder,
        };
        assert!(want, "{item:?}");
        seen.insert(format!("{:?}", item.standing));
    }
    assert_eq!(seen.len(), 4, "{seen:?}");
}

#[test]
fn rule_items_reach_their_depth_and_certify() {
    let mut g = Seeded::stream(3, "logic-test");
    for world in [World::Closed, World::Open] {
        for sampling in [Sampling::Natural, Sampling::Balanced] {
            let mut answers = BTreeSet::new();
            for depth in 0..=5 {
                for _ in 0..40 {
                    let item = logic_item(&mut g, depth, world, sampling, Templates::Train).expect("a stratified theory");
                    let verdict = crate::rules::close(&item.theory, world, 1 << 20).unwrap().answer(&item.statement).unwrap();
                    assert!(certifies(&item.theory, world, &item.statement, &verdict, 1 << 20));
                    assert_eq!((verdict.answer, verdict.proofs.first().and_then(|p| p.depth())), (item.answer, item.depth));
                    // A proved answer rests on the planted chain, so its proof has the requested depth.
                    if item.depth.is_some() {
                        assert_eq!(item.depth, Some(depth as u32), "{item:?}");
                    }
                    assert!(item.text.contains("Statement: "));
                    answers.insert(format!("{:?}", item.answer));
                }
            }
            let expected = if world == World::Open { 3 } else { 2 };
            assert_eq!(answers.len(), expected, "{world:?} {sampling:?}: {answers:?}");
        }
    }
}

#[test]
fn balanced_sampling_evens_out_the_answers() {
    let share = |sampling| {
        let mut g = Seeded::stream(8, "balance");
        let items: Vec<_> = (0..600).filter_map(|_| logic_item(&mut g, 2, World::Open, sampling, Templates::Train)).collect();
        items.iter().filter(|i| i.answer == Answer::True).count() as f64 / items.len() as f64
    };
    let (natural, balanced) = (share(Sampling::Natural), share(Sampling::Balanced));
    assert!((balanced - 1.0 / 3.0).abs() < 0.06, "{balanced}");
    assert!(natural < 0.25, "{natural}");
}

#[test]
fn held_out_wordings_differ_from_training_wordings() {
    let mut g = Seeded::stream(5, "wording");
    let train: BTreeSet<_> = (0..200).map(|_| logic_item(&mut g, 1, World::Closed, Sampling::Balanced, Templates::Train).unwrap().template).collect();
    let held: BTreeSet<_> = (0..200).map(|_| logic_item(&mut g, 1, World::Closed, Sampling::Balanced, Templates::HeldOut).unwrap().template).collect();
    assert!(train.is_disjoint(&held) && train.len() == 2 && held.len() == 2);
}

fn small() -> WorldConfig {
    WorldConfig { entities: 600, relations: 20, slots_per_entity: 3, ..WorldConfig::gate() }
}

#[test]
fn catalogs_reproduce_and_record_true_origins() {
    let world = catalog(&mut Seeded::stream(6, "catalog"), &small());
    assert_eq!(world, catalog(&mut Seeded::stream(6, "catalog"), &small()));
    assert_eq!(world.names.iter().collect::<BTreeSet<_>>().len(), world.names.len());
    let campaign = world.sources.len() as u32;
    for (a, &origin) in world.assertions.iter().zip(&world.origins) {
        let claim = world.claims[a.claim as usize];
        match world.sources[a.source as usize] {
            Source::Record => assert!(world.holds(&claim) && origin == 0),
            Source::Independent { .. } => assert_eq!(origin, a.source),
            Source::Copier { parent, .. } => assert_eq!(origin, parent),
            Source::Falsifier { parent } => assert!(origin == parent || (origin == campaign && !world.holds(&claim))),
        }
    }
    // About a fifth of the true segments are asserted by exactly one source.
    let mut count = std::collections::BTreeMap::new();
    for a in &world.assertions {
        let c = world.claims[a.claim as usize];
        *count.entry((c.entity, c.relation, c.interval)).or_insert(0) += 1;
    }
    let once = count.values().filter(|&&n| n == 1).count() as f64 / world.facts.len() as f64;
    assert!((0.15..0.35).contains(&once), "{once}");
}

#[test]
fn gold_statuses_follow_their_definitions() {
    let world = catalog(&mut Seeded::stream(7, "gold"), &small());
    let gold = gold(&world, 2);
    let mut origins = vec![BTreeSet::new(); world.claims.len()];
    for (a, &o) in world.assertions.iter().zip(&world.origins) {
        origins[a.claim as usize].insert(o);
    }
    let mut seen = BTreeSet::new();
    for (c, status) in gold.status.iter().enumerate() {
        let claim = &world.claims[c];
        seen.insert(*status);
        match status {
            Status::Verified => assert!(world.holds(claim) && origins[c].contains(&0)),
            Status::Supported => assert!(origins[c].len() >= 2 && !origins[c].contains(&0)),
            Status::Unverified => assert!(origins[c].len() < 2),
            Status::Refuted => assert!((0..world.claims.len()).any(|d| world.claims[d].conflicts(claim) && matches!(gold.status[d], Status::Verified | Status::Supported | Status::Unverified | Status::Superseded))),
            Status::Disputed => assert!((0..world.claims.len()).any(|d| world.claims[d].conflicts(claim) && gold.status[d] == Status::Disputed)),
            Status::Superseded => assert!(claim.interval.end().is_some()),
            Status::Unknown => panic!("asserted claims have a record"),
        }
    }
    assert_eq!(seen.len(), 6, "{seen:?}");
    // Verified claims are true, and copies alone never make a claim supported.
    let precision = |s: Status| {
        let of: Vec<usize> = (0..world.claims.len()).filter(|&c| gold.status[c] == s).collect();
        of.iter().filter(|&&c| world.holds(&world.claims[c])).count() as f64 / of.len() as f64
    };
    assert_eq!(precision(Status::Verified), 1.0);
    assert!(precision(Status::Supported) > precision(Status::Unverified), "{} {}", precision(Status::Supported), precision(Status::Unverified));
    assert!(precision(Status::Refuted) < 0.5, "{}", precision(Status::Refuted));
}

#[test]
fn status_items_cover_every_status() {
    let world = catalog(&mut Seeded::stream(8, "items"), &small());
    let gold = gold(&world, 2);
    let mut g = Seeded::stream(8, "draw");
    let mut seen = BTreeSet::new();
    for i in 0..700 {
        let templates = if i % 2 == 0 { Templates::Train } else { Templates::HeldOut };
        let item = status_item(&mut g, &world, &gold, templates);
        assert_eq!(item.status, gold.query(&world, &item.claim));
        assert_eq!(item.truth, world.holds(&item.claim));
        assert!(item.text.contains(&world.names[item.claim.entity as usize]) && item.text.contains(&relation_name(item.claim.relation)));
        assert_eq!(item.template < 2, templates == Templates::Train);
        seen.insert(item.status);
    }
    assert_eq!(seen.len(), 7, "{seen:?}");
}

#[test]
fn negated_pairs_flip_exactly_their_truth() {
    let mut g = Seeded::stream(11, "negation");
    for i in 0..400 {
        let (plain, negated) = arith_negation(&mut g, 1 + i % 5, Templates::Train);
        assert_eq!((plain.claim.left.clone(), plain.flaw), (negated.claim.left.clone(), negated.flaw));
        assert_ne!(plain.truth, negated.truth, "{} | {}", plain.text, negated.text);
        assert_ne!(plain.text, negated.text);
    }
    for world in [World::Closed, World::Open] {
        for _ in 0..100 {
            let (plain, negated) = logic_pair(&mut g, 2, world, Sampling::Balanced, Templates::Train, Variant::Negated).unwrap();
            let flipped = match plain.answer {
                Answer::True => Answer::False,
                Answer::False => Answer::True,
                other => other,
            };
            assert_eq!(negated.answer, flipped, "{world:?}: {}", plain.text);
            assert_eq!(plain.theory, negated.theory);
        }
    }
}

#[test]
fn weakened_pairs_differ_in_one_sentence() {
    let mut g = Seeded::stream(12, "weakened");
    let mut changed = 0;
    for _ in 0..200 {
        let (plain, weak) = logic_pair(&mut g, 2, World::Open, Sampling::Balanced, Templates::Train, Variant::Weakened).unwrap();
        let verdict = crate::rules::close(&weak.theory, World::Open, 1 << 20).unwrap().answer(&weak.statement).unwrap();
        assert!(certifies(&weak.theory, World::Open, &weak.statement, &verdict, 1 << 20));
        let (a, b): (Vec<&str>, Vec<&str>) = (plain.text.split(". ").collect(), weak.text.split(". ").collect());
        assert_eq!(a.iter().zip(&b).filter(|(x, y)| x != y).count(), 1, "{}\n{}", plain.text, weak.text);
        assert!(weak.text.contains("Some people who"));
        changed += usize::from(plain.answer != weak.answer);
    }
    // The planted rule usually carries the proof, so most answers change.
    assert!(changed > 100, "{changed}");
    assert!(logic_pair(&mut g, 0, World::Open, Sampling::Balanced, Templates::Train, Variant::Weakened).is_none());
}

/// An antonym is refuted exactly when the statement is proved, through the
/// disjoint pair both items declare; the texts differ only in the statement.
#[test]
fn antonyms_are_refuted_through_declared_disjoint_pairs() {
    let mut g = Seeded::stream(17, "antonym");
    assert!(logic_pair(&mut g, 2, World::Closed, Sampling::Balanced, Templates::Train, Variant::Antonym).is_none());
    let mut answers: BTreeMap<String, usize> = BTreeMap::new();
    for depth in [1, 2, 3, 4].repeat(75) {
        let (plain, opposite) = logic_pair(&mut g, depth, World::Open, Sampling::Balanced, Templates::Train, Variant::Antonym).unwrap();
        assert_eq!(plain.theory, opposite.theory);
        assert_eq!(opposite.answer == Answer::False, plain.answer == Answer::True, "{}\n{:?}", plain.text, opposite.answer);
        assert_ne!(opposite.answer, Answer::True);
        let body = |t: &str| t.split(" Statement: ").next().map(str::to_owned);
        assert_eq!(body(&plain.text), body(&opposite.text));
        let word = opposite.text.rsplit(' ').next().expect("a statement").trim_end_matches('.');
        assert!(body(&opposite.text).expect("a theory").contains(&format!(" {word}")), "{}", opposite.text);
        *answers.entry(format!("{:?}", opposite.answer)).or_insert(0) += 1;
    }
    assert!(answers.get("False").copied().unwrap_or(0) > 50 && answers.get("Unknown").copied().unwrap_or(0) > 50, "{answers:?}");
}

#[test]
fn temporal_pairs_change_their_standing() {
    let mut g = Seeded::stream(13, "contrast");
    for _ in 0..400 {
        let (a, b) = time_pair(&mut g, Templates::HeldOut);
        let want = match a.standing {
            Standing::Contradiction => matches!(b.standing, Standing::Succession { first_is_earlier: true }),
            _ => b.standing == Standing::Contradiction,
        };
        assert!(want, "{a:?} -> {b:?}");
    }
}

#[test]
fn edited_claims_are_labelled_anew() {
    let world = catalog(&mut Seeded::stream(14, "edits"), &small());
    let gold = gold(&world, 2);
    let mut g = Seeded::stream(14, "draw");
    let mut moved = 0;
    for _ in 0..300 {
        let item = status_item(&mut g, &world, &gold, Templates::Train);
        let swapped = edited(&mut g, &world, &gold, &item, Edit::SwappedEntities);
        assert_eq!((swapped.claim.entity, swapped.claim.value), (item.claim.value, item.claim.entity));
        let shifted = edited(&mut g, &world, &gold, &item, Edit::ShiftedDate);
        for e in [&swapped, &shifted] {
            assert_eq!((e.status, e.truth, e.template), (gold.query(&world, &e.claim), world.holds(&e.claim), item.template));
        }
        moved += usize::from(shifted.status != item.status);
    }
    assert!(moved > 30, "{moved}");
}

#[test]
fn ripple_answers_follow_from_the_facts() {
    let world = catalog(&mut Seeded::stream(15, "ripple"), &small());
    let mut g = Seeded::stream(15, "queries");
    let lines = Timelines::new(&mut g, &world);
    assert!(lines.aliases.iter().all(|a| !world.names.contains(a)));
    let holds_at = |c: &crate::world::Claim, y: i64| c.interval.start() <= y && c.interval.end().is_none_or(|e| y < e);
    for kind in [Ripple::Direct, Ripple::Inverse, Ripple::TwoHops, Ripple::Alias] {
        let mut made = 0;
        for _ in 0..200 {
            let Some(item) = lines.item(&mut g, kind) else { continue };
            made += 1;
            assert!(!item.answer.is_empty() && item.premises.iter().all(|p| world.holds(p) && holds_at(p, item.year)), "{item:?}");
            match kind {
                Ripple::TwoHops => assert_eq!((item.premises.len(), item.premises[0].value, item.answer), (2, item.premises[1].entity, BTreeSet::from([item.premises[1].value]))),
                Ripple::Inverse => assert_eq!(item.answer, item.premises.iter().map(|p| p.entity).collect()),
                Ripple::Alias => assert!(item.text.contains(&lines.aliases[item.premises[0].entity as usize])),
                Ripple::Direct => assert_eq!(item.answer, BTreeSet::from([item.premises[0].value])),
            }
        }
        assert!(made > 50, "{kind:?}: {made}");
    }
}

/// A year swap replaces the store of one year by a later one's: every slot
/// is asked without a year, and its change follows from the two stores.
#[test]
fn year_swaps_replace_the_store_and_name_each_slot_s_change() {
    let world = catalog(&mut Seeded::stream(16, "swap"), &small());
    let lines = Timelines::new(&mut Seeded::stream(16, "aliases"), &world);
    let holds_at = |c: &crate::world::Claim, y: i64| c.interval.start() <= y && c.interval.end().is_none_or(|e| y < e);
    for year in [1985, 2005] {
        let brute: Vec<_> = world.facts.iter().filter(|f| holds_at(f, year)).copied().collect();
        assert_eq!(lines.store(year), brute);
    }
    let swap = lines.swap(1990, 2005);
    assert_eq!(swap.items.len(), swap.new.len());
    let old: BTreeMap<(u32, u32), u32> = swap.old.iter().map(|c| ((c.entity, c.relation), c.value)).collect();
    let mut counts = BTreeMap::new();
    for item in &swap.items {
        *counts.entry(item.change).or_insert(0) += 1;
        assert_eq!(item.before, old.get(&(item.fact.entity, item.fact.relation)).copied(), "{item:?}");
        assert_eq!(item.change == Change::Kept, item.before == Some(item.after));
        assert_eq!(item.change == Change::Added, item.before.is_none());
        assert!(item.text.contains(&world.names[item.fact.entity as usize]) && !item.text.chars().any(|c| c.is_ascii_digit()), "{item:?}");
    }
    assert!([Change::Kept, Change::Changed, Change::Added].iter().all(|c| counts.get(c).copied().unwrap_or(0) > 20), "{counts:?}");
}

/// V2 infers copying from the catalog alone: copiers and their parents
/// come out dependent and independent sources independent, and its
/// statuses agree with the gold more often than counting distinct sources.
#[test]
fn support_discounts_copiers_without_provenance() {
    use crate::support::{support, CopyModel, Statuses};
    let world = catalog(&mut Seeded::stream(8, "support"), &WorldConfig { entities: 2000, ..small() });
    let v2 = support(&world, &CopyModel::gate(), &[]);
    let (mut copied, mut independent) = (Vec::new(), Vec::new());
    for (&(a, b), &p) in &v2.dependence {
        match (world.sources[a as usize], world.sources[b as usize]) {
            (Source::Independent { .. }, Source::Copier { parent, .. }) if parent == a => copied.push(p),
            (Source::Independent { .. }, Source::Independent { .. }) => independent.push(p),
            _ => {}
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    assert!(!copied.is_empty() && mean(&copied) > 0.9 && mean(&independent) < 0.1, "copied {copied:?}, independent {}", mean(&independent));
    let mut sources = vec![BTreeSet::new(); world.claims.len()];
    for a in &world.assertions {
        sources[a.claim as usize].insert(a.source);
    }
    let counted: Vec<u8> = sources.iter().map(|s| if s.contains(&0) { 3 } else if s.len() >= 2 { 2 } else { 1 }).collect();
    let (naive, truth) = (Statuses::decide(&world, &counted), gold(&world, 2));
    let agree = |s: &Statuses| (0..world.claims.len()).filter(|&c| s.status[c] == truth.status[c]).count();
    assert!(agree(&v2.statuses) > agree(&naive), "V2 {} vs counting {} of {} after {} rounds", agree(&v2.statuses), agree(&naive), world.claims.len(), v2.rounds);
}
