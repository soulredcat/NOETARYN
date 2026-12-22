// SPDX-License-Identifier: Apache-2.0
//! The turn tasks against an independent reading of their text, and the
//! dialogues against a policy that reads only the dialogue so far.

use std::collections::{BTreeSet, HashSet};

use super::*;
use crate::support::rng::Rng;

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

/// The responses of a policy that reads only the dialogue so far: slots
/// from the user's words, restaurants from the facts.
fn policy(d: &Dialogue) -> Vec<String> {
    let mut slots: [Option<String>; 4] = Default::default();
    let (mut ranked, mut phone, mut address) = (Vec::<(u64, String)>::new(), Vec::new(), Vec::new());
    let (mut offered, mut out) = (0, Vec::new());
    for e in &d.exchanges {
        for f in &e.facts {
            if let Some((name, r)) = f.split_once(" rating ") {
                ranked.push((r.parse().expect("a rating"), name.to_string()));
            } else if let Some((name, p)) = f.split_once(" phone ") {
                phone.push((name.to_string(), p.to_string()));
            } else if let Some((name, a)) = f.split_once(" address ") {
                address.push((name.to_string(), a.to_string()));
            }
        }
        ranked.sort_by_key(|r| std::cmp::Reverse(r.0));
        let text = e.user.as_deref().unwrap_or("").to_lowercase();
        let ws = words(&text);
        for w in &ws {
            for (slot, values) in [(0, &CUISINES[..]), (1, &DISTRICTS[..]), (3, &PRICES[..])] {
                if values.contains(w) {
                    slots[slot] = Some(w.to_string());
                }
            }
        }
        for pair in ws.windows(2).filter(|p| p[1] == "people" && p[0].parse::<u32>().is_ok()) {
            slots[2] = Some(pair[0].to_string());
        }
        let call = || format!("api_call {}", slots.iter().map(|s| s.clone().unwrap_or_default()).collect::<Vec<_>>().join(" "));
        let booked = |table: &[(String, String)]| table.iter().find(|(n, _)| *n == ranked[offered].1).expect("a fact of the booked place").1.clone();
        out.push(if !e.facts.is_empty() {
            format!("How about {}?", ranked[0].1)
        } else if text.contains("actually") {
            ANYTHING_ELSE.to_string()
        } else if text.contains("that is all") {
            call()
        } else if text.contains("something else") {
            offered += 1;
            format!("How about {}?", ranked[offered].1)
        } else if text.contains("fine") {
            BOOKED.to_string()
        } else if text.contains("phone") {
            format!("The phone number is {}.", booked(&phone))
        } else if text.contains("address") {
            format!("The address is {}.", booked(&address))
        } else {
            (0..4).find(|&s| slots[s].is_none()).map_or_else(call, |s| ASK[s].to_string())
        });
    }
    out
}

#[test]
fn dialogue_responses_follow_from_the_dialogue() {
    let mut rng = Rng::new(21);
    for task in DIALOGUE_TASKS {
        for held_out in [false, true] {
            for _ in 0..50 {
                let d = dialogue(&mut rng, task, held_out);
                let want: Vec<String> = d.exchanges.iter().map(|e| e.response.clone()).collect();
                assert_eq!(policy(&d), want, "{task:?}");
            }
        }
    }
}

#[test]
fn dialogue_wordings_split_into_train_and_held_out() {
    let mut rng = Rng::new(22);
    let mut utterances = |held_out| -> BTreeSet<String> {
        (0..200).flat_map(|i| dialogue(&mut rng, DIALOGUE_TASKS[i % 5], held_out).exchanges).filter_map(|e| e.user).collect()
    };
    let (train, held) = (utterances(false), utterances(true));
    assert!(train.len() > 50 && held.len() > 50);
    assert!(train.is_disjoint(&held));
}

/// A document's turns are the item's turns, the last carrying the answer,
/// and no generated text holds the separator or a line break.
#[test]
fn documents_close_every_turn() {
    let mut rng = Rng::stream(9, "documents");
    for task in TURN_TASKS {
        let item = turn_item(&mut rng, task, TurnConfig { turns: 5, events: 2, held_out: false, in_window: false });
        let doc = document(&turn_segments(&item));
        let pieces: Vec<&str> = doc.split(TURN_END).collect();
        assert_eq!(pieces.len(), item.turns.len() + 1, "{doc:?}");
        assert_eq!(pieces[..item.turns.len() - 1], item.turns[..item.turns.len() - 1]);
        assert_eq!(pieces[item.turns.len() - 1], format!("{} Answer: {}", item.turns.last().unwrap(), item.answer));
        assert!(pieces.last().unwrap().is_empty() && !doc.contains('\n'));
    }
    for task in DIALOGUE_TASKS {
        let d = dialogue(&mut rng, task, false);
        let doc = document(&dialogue_segments(&d));
        let pieces: Vec<&str> = doc.split(TURN_END).collect();
        assert_eq!(pieces.len(), d.exchanges.len() + 1);
        for (piece, e) in pieces.iter().zip(&d.exchanges) {
            assert!(piece.ends_with(&format!("System: {}", e.response)), "{piece:?}");
            assert_eq!(e.user.as_ref().is_some_and(|u| piece.contains(&format!("User: {u} "))), e.user.is_some());
        }
        assert!(!doc.contains('\n'));
    }
}
