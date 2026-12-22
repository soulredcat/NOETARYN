// SPDX-License-Identifier: Apache-2.0
//! The claim world: reproducible from its seed, labelled consistently with
//! its construction, covering every class it promises, and with disjoint
//! training and held-out wordings.

use super::*;
use crate::arith::replay;
use crate::rules::{certifies, Answer, World};
use crate::time::Standing;
use std::collections::BTreeSet;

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
    let gold = Gold::new(&world, 2);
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
    let gold = Gold::new(&world, 2);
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
