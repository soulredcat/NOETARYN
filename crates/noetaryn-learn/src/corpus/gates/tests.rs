// SPDX-License-Identifier: Apache-2.0
//! The gate generators against their definitions, and the turn tasks
//! against an independent reading of their text.

use super::*;
use std::collections::{BTreeSet, HashSet};

use crate::support::rng::Rng;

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

fn words(s: &str) -> Vec<&str> {
    s.split_whitespace().map(|w| w.trim_end_matches(['.', '?', ','])).collect()
}

fn find(list: &[&str], s: &str) -> Vec<usize> {
    words(s).iter().filter_map(|w| list.iter().position(|x| x == w)).collect()
}

/// Every answer the text supports, read from keywords alone: the story
/// re-simulated sentence by sentence, apart from the generator's state.
fn oracle(text: &str) -> BTreeSet<String> {
    let sentences: Vec<&str> = text.split_inclusive(['.', '?']).map(str::trim).filter(|s| !s.is_empty()).collect();
    let (question, story) = sentences.split_last().expect("a question");
    let (mut at, mut holder, mut rooms) = ([None; 12], [None; 8], vec![Vec::new(); 8]);
    let (mut gives, mut relations) = (Vec::new(), Vec::new());
    let enter = |rooms: &mut Vec<Vec<usize>>, o: usize, p: usize| {
        if rooms[o].last() != Some(&p) {
            rooms[o].push(p);
        }
    };
    for s in story {
        let (people, places, objects) = (find(&PEOPLE, s), find(&PLACES, s), find(&OBJECTS, s));
        let has = |k: &str| s.contains(k);
        if let Some(&d) = find(&DIRECTIONS, s).first() {
            let (p, q) = if has(" has the ") || s.starts_with("Heading") { (places[1], places[0]) } else { (places[0], places[1]) };
            relations.extend([(p, q, d), (q, p, d ^ 1)]);
        } else if has(" gave ") || has(" handed ") || has(" passed ") || has(" received ") {
            let (a, b) = if has(" received ") { (people[1], people[0]) } else { (people[0], people[1]) };
            gives.push((a, objects[0], b));
            holder[objects[0]] = Some(b);
        } else if has(" picked up ") || has(" took ") || has(" grabbed ") || has(" collected ") {
            holder[objects[0]] = Some(people[0]);
            if let Some(p) = at[people[0]] {
                enter(&mut rooms, objects[0], p);
            }
        } else if let Some(&o) = objects.first() {
            holder[o] = None;
        } else {
            at[people[0]] = Some(places[0]);
            (0..8).filter(|&o| holder[o] == Some(people[0])).for_each(|o| enter(&mut rooms, o, places[0]));
        }
    }
    let (people, places, objects) = (find(&PEOPLE, question), find(&PLACES, question), find(&OBJECTS, question));
    let asks = |k: &str| question.to_lowercase().contains(k);
    let latest = |f: &dyn Fn(&(usize, usize, usize)) -> bool| gives.iter().rev().find(|g| f(g)).copied();
    let found: Vec<&str> = if let Some(&d) = find(&DIRECTIONS, question).first() {
        let ws = words(question);
        let place_first = ws.iter().position(|w| *w == PLACES[places[0]]) < ws.iter().position(|w| *w == DIRECTIONS[d]);
        let fit = |&&(p, q, e): &&(usize, usize, usize)| e == d && if place_first { p == places[0] } else { q == places[0] };
        relations.iter().filter(fit).map(|&(p, q, _)| PLACES[if place_first { q } else { p }]).collect()
    } else if asks("before") {
        let r = &rooms[objects[0]];
        r.iter().position(|&x| x == places[0]).filter(|&i| i > 0).map(|i| PLACES[r[i - 1]]).into_iter().collect()
    } else if asks(" gave ") || asks(" give ") || asks(" get ") || asks(" hand ") || asks(" pass ") {
        let g = if objects.is_empty() {
            latest(&|g| g.0 == people[0] && g.2 == people[1]).map(|g| OBJECTS[g.1])
        } else if asks(" gave ") || asks(" get ") {
            latest(&|g| g.1 == objects[0] && g.2 == people[0]).map(|g| PEOPLE[g.0])
        } else {
            latest(&|g| g.0 == people[0] && g.1 == objects[0]).map(|g| PEOPLE[g.2])
        };
        g.into_iter().collect()
    } else if let Some(&o) = objects.first() {
        rooms[o].last().map(|&p| PLACES[p]).into_iter().collect()
    } else {
        at[people[0]].map(|p: usize| PLACES[p]).into_iter().collect()
    };
    found.into_iter().map(String::from).collect()
}

#[test]
fn turn_items_answer_from_their_text() {
    let mut rng = Rng::stream(5, "turns");
    for task in TURN_TASKS {
        for held_out in [false, true] {
            for i in 0..300 {
                let config = TurnConfig { turns: 4 + i % 13, events: 1 + i % 4, held_out, in_window: i % 5 == 0 };
                let item = turn_item(&mut rng, task, config);
                let answer = BTreeSet::from([item.answer.clone()]);
                assert_eq!(oracle(&item.turns.join(" ")), answer, "{item:?}");
                let question = item.turns.last().unwrap();
                assert!(question.ends_with('?') && question.matches('?').count() == 1);
                if config.in_window {
                    assert_eq!((item.turns.len(), item.support.clone()), (1, vec![0]));
                    continue;
                }
                assert!(item.turns.len() == config.turns + 1 && !question.contains('.'));
                assert!(!item.support.is_empty() && item.support.iter().all(|&t| t < config.turns), "{item:?}");
                assert!(item.support.iter().any(|&t| item.turns[t].contains(&item.answer)), "{item:?}");
                // A single supporting fact answers on its own.
                if matches!(task, TurnTask::OneFact | TurnTask::TwoArguments | TurnTask::ThreeArguments) {
                    assert_eq!(oracle(&format!("{} {question}", item.turns[item.support[0]])), answer, "{item:?}");
                }
            }
        }
    }
}

#[test]
fn turn_wordings_split_into_train_and_held_out() {
    let vocabulary: Vec<&str> = PEOPLE.iter().chain(&PLACES).chain(&OBJECTS).chain(&DIRECTIONS).copied().collect();
    let shape = |s: &str| -> String { s.split_whitespace().map(|w| if vocabulary.contains(&w.trim_end_matches(['.', '?', ','])) { "X" } else { w }).collect::<Vec<_>>().join(" ") };
    let shapes = |held_out| -> HashSet<String> {
        let mut rng = Rng::stream(6, "turn-wording");
        let mut out = HashSet::new();
        for task in TURN_TASKS {
            for _ in 0..200 {
                let item = turn_item(&mut rng, task, TurnConfig { turns: 6, events: 3, held_out, in_window: false });
                out.extend(item.turns.iter().flat_map(|t| t.split_inclusive(['.', '?'])).map(|s| shape(s.trim())).filter(|s| !s.is_empty()));
            }
        }
        out
    };
    let (train, held) = (shapes(false), shapes(true));
    assert!(train.len() >= 15 && held.len() >= 15, "{train:?} {held:?}");
    assert!(train.is_disjoint(&held), "{:?}", train.intersection(&held).collect::<Vec<_>>());
    let config = TurnConfig { turns: 5, events: 2, held_out: false, in_window: false };
    assert_eq!(turn_item(&mut Rng::stream(7, "t"), TurnTask::ThreeFacts, config), turn_item(&mut Rng::stream(7, "t"), TurnTask::ThreeFacts, config));
}
