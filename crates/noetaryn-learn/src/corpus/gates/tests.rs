// SPDX-License-Identifier: Apache-2.0
//! The gate generators against their definitions.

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
            assert!(q.contains(&p.name()) && (q.ends_with('?') || q.ends_with('.')) && answer == p.value(&world, a));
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

#[test]
fn needle_items_answer_from_their_context() {
    let mut rng = Rng::new(31);
    for (keys, values, queries, distractors, bytes) in [(1, 1, 1, 0, 300), (4, 2, 2, 3, 4096), (8, 3, 4, 2, 16384)] {
        for _ in 0..20 {
            let item = needle_item(&mut rng, Needles { keys, values, queries, distractors, bytes });
            assert!((bytes..bytes + 64).contains(&item.context.len()), "{} bytes", item.context.len());
            let found: Vec<(&str, &str)> = item.context.split('.').filter_map(|s| s.trim().strip_prefix("The code for ")?.split_once(" is ")).collect();
            assert_eq!(found.len(), keys - queries + queries * (values + distractors));
            assert_eq!(found.iter().map(|(_, c)| c).collect::<BTreeSet<_>>().len(), found.len(), "distinct codes");
            let asked: Vec<&str> = item.question.split("codes for ").nth(1).and_then(|s| s.split('?').next()).expect("the question names keys").split(" and ").collect();
            assert_eq!(asked.len(), queries);
            let codes = |k: &str| found.iter().filter(|(n, _)| *n == k).map(|(_, c)| *c).collect::<Vec<_>>();
            let want: Vec<String> = asked.iter().map(|k| format!("{k}: {}", codes(k).join(", "))).collect();
            assert_eq!(item.answer, want.join("; "));
            for k in &asked {
                assert_eq!(codes(k).len(), values);
                let close = found.iter().filter(|(n, _)| n.len() == k.len() && n.bytes().zip(k.bytes()).filter(|(a, b)| a != b).count() == 1).count();
                assert!(close >= distractors, "near-duplicate distractors of {k}");
            }
        }
    }
}

#[test]
fn grounded_sessions_frame_the_fact_each_question_needs() {
    use noetaryn_cognition::answer::MEMORY_TOP;
    let mut rng = Rng::stream(5, "grounded");
    let world = bio_world(&mut rng);
    let mut taken = BTreeSet::new();
    let mut questions = [BTreeSet::new(), BTreeSet::new()];
    for (s, held_out) in [false, true].into_iter().cycle().take(40).enumerate() {
        let cfg = SessionConfig { known: 6, absent: 6, questions: 12, held_out };
        let known = people_of(&mut rng, &world, cfg.known, held_out, &mut taken);
        let absent = people_of(&mut rng, &world, cfg.absent, held_out, &mut taken);
        assert!(known.iter().chain(&absent).all(|p| held_out_name(&p.name()) == held_out));
        let session = session(&mut rng, &world, &known, &absent, &cfg);
        assert_eq!(session.events.iter().filter(|e| matches!(e, Event::Learn { .. })).count(), 1, "session {s}");
        let framed = replay(&session, MEMORY_TOP);
        assert_eq!(framed.len(), cfg.questions);
        for FramedTurn { text, event, .. } in framed {
            let Event::Ask { class, question, reply, object, .. } = event else { unreachable!("replay frames questions") };
            let names: Vec<String> = known.iter().chain(&absent).map(Person::name).collect();
            questions[held_out as usize].insert(names.iter().fold(question.clone(), |q, n| q.replace(n, "NAME")));
            assert!(text.ends_with(&format!("Question:\n{question}")) || text == *question, "{text}");
            match (class, object) {
                (TurnClass::Abstention, None) => assert!(DECLINE.contains(&reply.as_str()) && absent.iter().any(|p| question.contains(&p.name()))),
                (_, Some(v)) => {
                    let line = text.lines().find(|l| l.ends_with(&format!(" {v} (review=supported)")));
                    assert!(line.is_some(), "{class:?} {question}: {text}");
                    assert!(reply.contains(v.as_str()));
                }
                _ => panic!("a declined question has no object, every other one has"),
            }
        }
    }
    assert!(questions[0].is_disjoint(&questions[1]), "training and held-out wordings never mix");
}

/// The held-out sessions of seed 77 before the training family's wordings
/// grew; the exam must not change when the training family does.
const HELD_OUT_SESSIONS: &str = "151d38bdc01e367a926aee74a0179fe994d8bd134e271118846c132f3a8e897a";

#[test]
fn held_out_sessions_are_unchanged_by_the_training_family() {
    let mut rng = Rng::stream(77, "held-out-pin");
    let world = bio_world(&mut rng);
    let cfg = SessionConfig { known: 4, absent: 4, questions: 3, held_out: true };
    let mut taken = BTreeSet::new();
    let sessions: Vec<Session> = (0..200).map(|_| {
        let known = people_of(&mut rng, &world, 4, true, &mut taken);
        let absent = people_of(&mut rng, &world, 4, true, &mut taken);
        session(&mut rng, &world, &known, &absent, &cfg)
    }).collect();
    let digest = noetaryn_store::Digest::of(&serde_json::to_vec(&sessions).unwrap()).to_hex();
    assert_eq!(digest, HELD_OUT_SESSIONS);
}

/// Lowercase words of a wording, without its `{n}` slot and without the
/// possessive ending.
fn wording_words(text: &str) -> BTreeSet<String> {
    text.replace("{n}", " ").split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty() && *w != "s").map(|w| w.trim_end_matches("'s").to_lowercase()).collect()
}

#[test]
fn training_wordings_never_use_the_held_out_words() {
    let mut rng = Rng::stream(5, "wordings");
    let world = bio_world(&mut rng);
    let p = people(&mut rng, &world, 1, &mut BTreeSet::new()).remove(0);
    let name = p.name();
    let mut held_out = BTreeSet::new();
    for a in ATTRIBUTES {
        for _ in 0..64 {
            held_out.insert(question(&mut rng, &world, &p, a, true).0.replace(&name, "{n}"));
        }
    }
    let cfg = SessionConfig { known: 2, absent: 1, questions: 6, held_out: true };
    for _ in 0..400 {
        let s = session(&mut rng, &world, std::slice::from_ref(&p), std::slice::from_ref(&p), &cfg);
        s.events.iter().filter_map(|e| match e { Event::Ask { class: TurnClass::FollowUp, question, .. } => Some(question.clone()), _ => None }).for_each(|q| { held_out.insert(q); });
    }
    assert_eq!(held_out.len(), 2 * 2 * ATTRIBUTES.len(), "two held-out questions and follow-ups per attribute");
    let held_out_words: BTreeSet<String> = held_out.iter().flat_map(|h| wording_words(h)).collect();
    // Each base form comes from a held-out wording; the rest are inflections.
    let bases = ["day", "birthday", "birthplace", "grow", "graduate", "attend", "specialization", "employer", "hold", "position", "workplace", "go"];
    assert!(bases.iter().all(|w| HELD_OUT_WORDS.contains(w) && held_out_words.contains(*w)), "{held_out_words:?}");
    let written: BTreeSet<String> = ATTRIBUTES.iter().flat_map(|&a| training_questions(a).iter().chain(training_follow_ups(a))).flat_map(|f| wording_words(f)).collect();
    for a in ATTRIBUTES {
        let (questions, follow_ups) = (composed(&QUESTION_FRAMES, a), composed(&FOLLOW_UP_FRAMES, a));
        let written_forms = training_questions(a).iter().map(|f| f.to_string());
        let forms: Vec<String> = written_forms.chain(questions.iter().cloned()).chain(training_follow_ups(a).iter().map(|f| f.to_string())).chain(follow_ups.iter().cloned()).collect();
        for family in [training_questions(a), training_follow_ups(a)] {
            assert_eq!(family.iter().collect::<BTreeSet<_>>().len(), family.len(), "{a:?}: distinct wordings");
        }
        let first_follow_up = training_questions(a).len() + questions.len();
        for (i, form) in forms.iter().enumerate() {
            let words = wording_words(form);
            assert!(HELD_OUT_WORDS.iter().all(|w| !words.contains(*w)), "{form} uses a held-out word");
            assert!(held_out.iter().all(|h| wording_words(h) != words), "{form} rewords a held-out wording");
            assert!(words.is_subset(&written), "{form} holds a word no hand-written training wording holds");
            let follow = i >= first_follow_up;
            assert_eq!(noetaryn_cognition::answer::refers_back(form), follow, "{form}: only follow-ups refer back");
            assert_eq!(form.contains("{n}"), !follow, "{form}");
        }
    }
}

#[test]
fn composed_wordings_put_every_frame_with_every_attribute() {
    let mut rng = Rng::stream(9, "composed");
    for a in ATTRIBUTES {
        let questions: BTreeSet<String> = composed(&QUESTION_FRAMES, a).into_iter().collect();
        assert_eq!(questions.len(), QUESTION_FRAMES.len() * nouns(a).len());
        // Hand-written wordings that no frame composes are drawn only from
        // the hand-written half.
        let only_written = training_questions(a).iter().filter(|f| !questions.contains(**f)).count();
        let expected = 4000 * only_written / (2 * training_questions(a).len());
        let (mut written, mut seen) = (0usize, BTreeSet::new());
        for _ in 0..4000 {
            let q = training_question(&mut rng, a);
            if questions.contains(&q) { seen.insert(q); } else { assert!(training_questions(a).contains(&q.as_str())); written += 1; }
        }
        assert_eq!(seen, questions, "{a:?}: every composed wording is drawn");
        assert!(written.abs_diff(expected) < 200, "{a:?}: half the questions are hand-written ({written}, expected {expected})");
        assert!(composed(&FOLLOW_UP_FRAMES, a).contains(&training_follow_up(&mut Rng::stream(3, "f"), a)) || training_follow_ups(a).contains(&training_follow_up(&mut Rng::stream(3, "f"), a).as_str()));
    }
}
