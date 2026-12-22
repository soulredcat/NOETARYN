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
fn work_cities_compose_from_employer_records() {
    let mut rng = Rng::stream(11, "two-hop");
    let world = bio_world(&mut rng);
    let without = [Attribute::BirthDate, Attribute::BirthCity, Attribute::University, Attribute::Major, Attribute::Employer];
    for (i, p) in people(&mut rng, &world, 200, &mut std::collections::BTreeSet::new()).iter().enumerate() {
        let wording = Wording { held_out: i % 2 == 1, shuffled: i % 3 == 0, full_name: true };
        let bio = biography_of(&mut rng, &world, p, wording, &without);
        assert_eq!(bio.matches(". ").count() + 1, without.len());
        assert!(bio.contains(&p.value(&world, Attribute::Employer)));
        let city = p.value(&world, Attribute::EmployerCity);
        assert!(city == p.value(&world, Attribute::BirthCity) || !bio.contains(&city), "{bio}");
        let record = employer_record(&mut rng, &world, p.employer, wording.held_out);
        assert!(record.contains(&world.employers[p.employer].0) && record.contains(&city), "{record}");
    }
    let p = &people(&mut Rng::stream(12, "p"), &world, 1, &mut std::collections::BTreeSet::new())[0];
    let full = Wording { held_out: false, shuffled: true, full_name: false };
    assert_eq!(biography(&mut Rng::stream(13, "b"), &world, p, full), biography_of(&mut Rng::stream(13, "b"), &world, p, full, &ATTRIBUTES));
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

#[test]
fn mqar_queries_recall_their_pairs() {
    let mut rng = Rng::stream(8, "mqar");
    let task = Mqar { vocab: 8192, length: 256, pairs: 16, power: 0.01 };
    let (mut near, mut all) = (0, 0);
    for _ in 0..200 {
        let item = mqar(&mut rng, &task);
        assert_eq!((item.tokens.len(), item.targets.len()), (256, 256));
        let context = &item.tokens[..32];
        let keys: BTreeSet<u32> = context.iter().step_by(2).copied().collect();
        assert!(keys.len() == 16 && keys.iter().all(|&k| (1..4096).contains(&k)) && context.iter().skip(1).step_by(2).all(|&v| v >= 4096));
        let scored: Vec<usize> = (0..256).filter(|&i| item.targets[i].is_some()).collect();
        assert_eq!(scored.iter().map(|&i| item.tokens[i]).collect::<BTreeSet<_>>(), keys);
        for &i in &scored {
            assert!(i >= 32 && (i - 32) % 2 == 0);
            let at = context.iter().step_by(2).position(|&k| k == item.tokens[i]).expect("a query is a key");
            assert_eq!(item.targets[i], Some(context[2 * at + 1]));
            near += usize::from((i - 32) / 2 < 28);
            all += 1;
        }
    }
    // Uniform gaps would put a quarter of the queries in the first quarter.
    assert!(near as f64 / all as f64 > 0.5, "{near} of {all}");
    assert_eq!(mqar(&mut Rng::stream(9, "m"), &task), mqar(&mut Rng::stream(9, "m"), &task));
}

#[test]
fn interference_queries_recall_the_target_pairs() {
    for (rho, lo, hi) in [(0.0, 0.0, 0.01), (0.85, 0.6, 0.85)] {
        let task = Interference { vocab: 8192, pairs: 64, key_tokens: 8, stream: 6400, correlation: rho };
        let item = interference(&mut Rng::stream(10, "interference"), &task);
        assert_eq!((item.tokens.len(), item.targets.len()), (6400 + 64 * 8, 6400 + 64 * 8));
        assert!(item.targets[..6400].iter().all(Option::is_none));
        let pairs: Vec<(&[u32], u32)> = (0..64).map(|i| (&item.tokens[9 * i..9 * i + 8], item.tokens[9 * i + 8])).collect();
        let mut queried = BTreeSet::new();
        for q in 0..64 {
            let (start, end) = (6400 + 8 * q, 6400 + 8 * q + 8);
            assert!(item.targets[start..end - 1].iter().all(Option::is_none));
            let key = &item.tokens[start..end];
            let &(_, value) = pairs.iter().find(|(k, _)| *k == key).expect("a query is a target key");
            assert_eq!(item.targets[end - 1], Some(value));
            queried.insert(key.to_vec());
        }
        assert_eq!(queried.len(), 64);
        let mut p = 9 * 64;
        while p + 8 < 6400 {
            assert!(!queried.contains(&item.tokens[p..p + 8]), "a distractor repeats a target key");
            p += 9;
        }
        let mut agree = Vec::new();
        for i in 0..64 {
            for j in i + 1..64 {
                agree.push((0..8).filter(|&t| pairs[i].0[t] == pairs[j].0[t]).count() as f64 / 8.0);
            }
        }
        let mean = agree.iter().sum::<f64>() / agree.len() as f64;
        assert!((lo..hi).contains(&mean), "rho {rho}: {mean}");
    }
}

/// The subgroup generated by every commutator x⁻¹y⁻¹xy.
fn derived(g: &GroupTable) -> GroupTable {
    let inverse = |x: &[u8]| {
        let mut inv = vec![0u8; x.len()];
        for (i, &v) in x.iter().enumerate() {
            inv[v as usize] = i as u8;
        }
        inv
    };
    let mut commutators = BTreeSet::new();
    for x in &g.elements {
        for y in &g.elements {
            commutators.insert(compose(&compose(&compose(&inverse(x), &inverse(y)), x), y));
        }
    }
    GroupTable::closure(&commutators.into_iter().collect::<Vec<_>>())
}

#[test]
fn groups_have_their_orders_and_derived_series() {
    let series = |g: Group| {
        let mut t = g.table();
        let mut orders = vec![t.order()];
        for _ in 0..3 {
            t = derived(&t);
            orders.push(t.order());
        }
        orders
    };
    assert_eq!(series(Group::S5), [120, 60, 60, 60], "S5 is not solvable");
    assert_eq!(series(Group::A5), [60, 60, 60, 60], "A5 is perfect");
    assert_eq!(series(Group::A4Z5), [60, 4, 1, 1], "A4 × Z5 is solvable");
}

#[test]
fn state_items_carry_the_prefix_product() {
    let mut rng = Rng::new(7);
    for g in GROUPS {
        let t = g.table();
        let item = state_item(&mut rng, &t, 1000);
        let mut state: Vec<u8> = (0..t.elements[0].len() as u8).collect();
        for (&token, target) in item.tokens.iter().zip(&item.targets) {
            state = compose(&state, &t.elements[token as usize]);
            assert_eq!(t.elements[target.expect("every position is scored") as usize], state);
        }
        assert_eq!(item.tokens.iter().collect::<HashSet<_>>().len(), t.order(), "draws cover the group");
    }
}

/// Every variable and its value, read from the context's assignments in order.
fn resolve(context: &str) -> Vec<(String, String)> {
    let mut values: Vec<(String, String)> = Vec::new();
    for sentence in context.split('.') {
        let Some(rest) = sentence.trim().strip_prefix("VAR ") else { continue };
        let (name, source) = rest.split_once(" = ").expect("an assignment");
        let value = match source.strip_prefix("VAR ") {
            Some(from) => values.iter().find(|(n, _)| n == from).expect("assigned before use").1.clone(),
            None => source.to_string(),
        };
        values.push((name.to_string(), value));
    }
    values
}

#[test]
fn tracking_items_answer_from_their_context() {
    let mut rng = Rng::new(11);
    for (chains, hops, bytes) in [(1, 1, 200), (2, 8, 2048), (4, 8, 16384)] {
        for _ in 0..20 {
            let item = track_item(&mut rng, Tracking { chains, hops, bytes });
            assert!((bytes..bytes + 64).contains(&item.context.len()), "{} bytes", item.context.len());
            let values = resolve(&item.context);
            assert_eq!(values.len(), chains * (hops + 1));
            assert_eq!(values.iter().map(|(n, _)| n).collect::<BTreeSet<_>>().len(), values.len(), "distinct names");
            assert_eq!(values.iter().map(|(_, v)| v).collect::<BTreeSet<_>>().len(), chains, "one value per chain");
            let asked = item.question.split("value ").nth(1).and_then(|s| s.split('?').next()).expect("the question names a value");
            let want: Vec<&str> = values.iter().filter(|(_, v)| v == asked).map(|(n, _)| n.as_str()).collect();
            assert_eq!(want.len(), hops + 1);
            assert_eq!(item.answer, want.join(", "));
        }
    }
}
