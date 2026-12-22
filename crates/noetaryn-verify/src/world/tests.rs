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
