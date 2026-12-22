// SPDX-License-Identifier: Apache-2.0
//! Turn tasks for the working-state gate (docs/research/WORKING-STATE.md):
//! the forms of bAbI's first five tasks (Weston et al., 2015, "Towards
//! AI-complete question answering") with their facts spread over turns, as
//! BABILong spreads them over a long context (Kuratov et al., 2024). A
//! simulated world of people, rooms and objects produces the story, every
//! answer is read from the simulation, and the turns that hold its
//! supporting facts are recorded. Outside the window the question is a turn
//! of its own after the story; inside, story and question share one turn.
//! Each event and question has two training and two held-out wordings.
//! Names, rooms and objects are this generator's own.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

pub const PEOPLE: [&str; 12] = ["Avery", "Blake", "Casey", "Devon", "Emery", "Finley", "Harper", "Jordan", "Kendall", "Logan", "Morgan", "Quinn"];
pub const PLACES: [&str; 8] = ["kitchen", "garden", "office", "hallway", "bedroom", "cellar", "library", "studio"];
pub const OBJECTS: [&str; 8] = ["lantern", "ledger", "kettle", "compass", "satchel", "violin", "basket", "hammer"];
/// Directions in opposite pairs: d ^ 1 is the opposite of d.
pub const DIRECTIONS: [&str; 4] = ["north", "south", "east", "west"];

/// The five task forms: one, two or three supporting facts, and relations
/// of two and of three arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnTask {
    OneFact,
    TwoFacts,
    ThreeFacts,
    TwoArguments,
    ThreeArguments,
}

pub const TURN_TASKS: [TurnTask; 5] = [TurnTask::OneFact, TurnTask::TwoFacts, TurnTask::ThreeFacts, TurnTask::TwoArguments, TurnTask::ThreeArguments];

impl TurnTask {
    /// The fewest story events that can pose the task.
    pub fn min_events(self) -> usize {
        match self {
            TurnTask::OneFact | TurnTask::TwoArguments => 1,
            TurnTask::TwoFacts => 2,
            TurnTask::ThreeFacts | TurnTask::ThreeArguments => 3,
        }
    }
}

/// Story turns before the question, events per turn, held-out wordings,
/// and whether the question shares the story's single turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnConfig {
    pub turns: usize,
    pub events: usize,
    pub held_out: bool,
    pub in_window: bool,
}

/// An item: its turns (the question last), the answer, and the story turns
/// that hold its supporting facts, in order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnItem {
    pub task: TurnTask,
    pub turns: Vec<String>,
    pub answer: String,
    pub support: Vec<usize>,
}

const MOVE: [&str; 4] = ["{a} went to the {p}.", "{a} walked into the {p}.", "{a} headed to the {p}.", "{a} made their way to the {p}."];
const TAKE: [&str; 4] = ["{a} picked up the {o}.", "{a} took the {o}.", "{a} grabbed the {o}.", "{a} collected the {o}."];
const DROP: [&str; 4] = ["{a} put down the {o}.", "{a} dropped the {o}.", "{a} set down the {o}.", "{a} left the {o} behind."];
const GIVE: [&str; 4] = ["{a} gave the {o} to {b}.", "{a} handed the {o} to {b}.", "{a} passed the {o} to {b}.", "{b} received the {o} from {a}."];
const RELATE: [&str; 4] = ["The {p} is {d} of the {q}.", "The {p} lies {d} of the {q}.", "The {q} has the {p} to its {d}.", "Heading {d} from the {q} leads to the {p}."];

/// The story's sentences with their turns, in one wording family.
struct Story {
    sentences: Vec<(usize, String)>,
    wording: usize,
}

impl Story {
    fn say(&mut self, rng: &mut Rng, turn: usize, forms: &[&str; 4], fill: &[(&str, &str)]) {
        let mut s = forms[self.wording + rng.index(2)].to_string();
        for (key, value) in fill {
            s = s.replace(key, value);
        }
        self.sentences.push((turn, s));
    }
}

/// Draws an item of `task`; the story must have room for the task's events.
pub fn turn_item(rng: &mut Rng, task: TurnTask, config: TurnConfig) -> TurnItem {
    assert!(config.turns.max(1) * config.events >= task.min_events(), "{} turns of {} events cannot pose {task:?}", config.turns, config.events);
    loop {
        if let Some(item) = attempt(rng, task, config) {
            return item;
        }
    }
}

type Question = ([String; 2], String, Vec<usize>);

fn attempt(rng: &mut Rng, task: TurnTask, config: TurnConfig) -> Option<TurnItem> {
    let turns = config.turns.max(1);
    let mut story = Story { sentences: Vec::new(), wording: if config.held_out { 2 } else { 0 } };
    let ([train, held], answer, mut support) = match task {
        TurnTask::TwoArguments => relations(rng, &mut story, turns, config.events)?,
        _ => simulate(rng, &mut story, task, turns, config.events)?,
    };
    support.sort_unstable();
    support.dedup();
    let mut text = vec![String::new(); turns];
    for (turn, s) in story.sentences {
        let t = &mut text[turn];
        if !t.is_empty() {
            t.push(' ');
        }
        t.push_str(&s);
    }
    let question = if config.held_out { held } else { train };
    if config.in_window {
        let story = text.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
        return Some(TurnItem { task, turns: vec![format!("{story} {question}")], answer, support: vec![0] });
    }
    text.push(question);
    Some(TurnItem { task, turns: text, answer, support })
}

/// The simulation's state, with the turns that established each part.
#[derive(Default)]
struct World {
    /// Each person's room and the turn they went there.
    at: [Option<(usize, usize)>; 12],
    /// Each object's holder and the turn they took or received it.
    holder: [Option<(usize, usize)>; 8],
    /// The turn each object was last put down.
    dropped: [Option<usize>; 8],
    /// Each object's rooms in order, with the two turns that put it there.
    trail: [Vec<(usize, [usize; 2])>; 8],
    /// Every hand-over as (giver, object, receiver, turn).
    gives: Vec<[usize; 4]>,
}

impl World {
    fn arrive(&mut self, o: usize, place: usize, support: [usize; 2]) {
        if self.trail[o].last().map(|&(p, _)| p) != Some(place) {
            self.trail[o].push((place, support));
        }
    }
}

fn simulate(rng: &mut Rng, story: &mut Story, task: TurnTask, turns: usize, events: usize) -> Option<Question> {
    let mut w = World::default();
    for turn in 0..turns {
        for _ in 0..events {
            let a = rng.index(PEOPLE.len());
            let held: Vec<usize> = (0..OBJECTS.len()).filter(|&o| w.holder[o].is_some_and(|(h, _)| h == a)).collect();
            let roll = rng.index(10);
            match w.at[a] {
                Some(_) if task == TurnTask::ThreeArguments && !held.is_empty() && roll < 5 => {
                    let (o, b) = (held[rng.index(held.len())], (a + 1 + rng.index(PEOPLE.len() - 1)) % PEOPLE.len());
                    story.say(rng, turn, &GIVE, &[("{a}", PEOPLE[a]), ("{o}", OBJECTS[o]), ("{b}", PEOPLE[b])]);
                    w.holder[o] = Some((b, turn));
                    w.gives.push([a, o, b, turn]);
                }
                Some((place, moved)) if task != TurnTask::OneFact && roll < 7 => {
                    let here = |o: usize| w.holder[o].is_none() && w.trail[o].last().is_none_or(|&(p, _)| p == place);
                    let free: Vec<usize> = (0..OBJECTS.len()).filter(|&o| here(o)).collect();
                    if !held.is_empty() && (roll < 3 || free.is_empty()) {
                        let o = held[rng.index(held.len())];
                        story.say(rng, turn, &DROP, &[("{a}", PEOPLE[a]), ("{o}", OBJECTS[o])]);
                        w.holder[o] = None;
                        w.dropped[o] = Some(turn);
                    } else if !free.is_empty() {
                        let o = free[rng.index(free.len())];
                        story.say(rng, turn, &TAKE, &[("{a}", PEOPLE[a]), ("{o}", OBJECTS[o])]);
                        w.holder[o] = Some((a, turn));
                        w.arrive(o, place, [moved, turn]);
                    }
                }
                _ => {
                    let p = rng.index(PLACES.len());
                    story.say(rng, turn, &MOVE, &[("{a}", PEOPLE[a]), ("{p}", PLACES[p])]);
                    w.at[a] = Some((p, turn));
                    for o in held {
                        let taken = w.holder[o].map_or(turn, |(_, t)| t);
                        w.arrive(o, p, [taken, turn]);
                    }
                }
            }
        }
    }
    match task {
        TurnTask::OneFact => {
            let seen: Vec<usize> = (0..PEOPLE.len()).filter(|&a| w.at[a].is_some()).collect();
            let a = *seen.get(rng.index(seen.len().max(1)))?;
            let (p, turn) = w.at[a]?;
            Some(([format!("Where is {}?", PEOPLE[a]), format!("In which room is {} now?", PEOPLE[a])], PLACES[p].into(), vec![turn]))
        }
        TurnTask::TwoFacts => {
            let placed: Vec<usize> = (0..OBJECTS.len()).filter(|&o| !w.trail[o].is_empty()).collect();
            let o = *placed.get(rng.index(placed.len().max(1)))?;
            let &(p, [s0, s1]) = w.trail[o].last()?;
            let mut support = vec![s0, s1];
            support.extend(w.dropped[o].filter(|_| w.holder[o].is_none()));
            Some(([format!("Where is the {}?", OBJECTS[o]), format!("In which room is the {} now?", OBJECTS[o])], PLACES[p].into(), support))
        }
        TurnTask::ThreeFacts => {
            // A room the object reached once, after another room.
            let once = |o: usize, i: usize| w.trail[o].iter().filter(|&&(p, _)| p == w.trail[o][i].0).count() == 1;
            let options: Vec<(usize, usize)> = (0..OBJECTS.len()).flat_map(|o| (1..w.trail[o].len()).map(move |i| (o, i))).filter(|&(o, i)| once(o, i)).collect();
            let &(o, i) = options.get(rng.index(options.len().max(1)))?;
            let ((before, s0), (p, s1)) = (w.trail[o][i - 1], w.trail[o][i]);
            let question = [format!("Where was the {} before the {}?", OBJECTS[o], PLACES[p]), format!("Before it reached the {}, where was the {}?", PLACES[p], OBJECTS[o])];
            Some((question, PLACES[before].into(), [s0, s1].concat()))
        }
        TurnTask::ThreeArguments | TurnTask::TwoArguments => {
            let [a, o, b, _] = *w.gives.get(rng.index(w.gives.len().max(1)))?;
            let (question, g, answer) = match rng.index(3) {
                0 => {
                    let g = latest(&w.gives, [None, Some(o), Some(b)])?;
                    ([format!("Who gave the {} to {}?", OBJECTS[o], PEOPLE[b]), format!("From whom did {} get the {}?", PEOPLE[b], OBJECTS[o])], g, PEOPLE[g[0]])
                }
                1 => {
                    let g = latest(&w.gives, [Some(a), None, Some(b)])?;
                    ([format!("What did {} give to {}?", PEOPLE[a], PEOPLE[b]), format!("Which object did {} hand to {}?", PEOPLE[a], PEOPLE[b])], g, OBJECTS[g[1]])
                }
                _ => {
                    let g = latest(&w.gives, [Some(a), Some(o), None])?;
                    ([format!("Who did {} give the {} to?", PEOPLE[a], OBJECTS[o]), format!("To whom did {} pass the {}?", PEOPLE[a], OBJECTS[o])], g, PEOPLE[g[2]])
                }
            };
            Some((question, answer.into(), vec![g[3]]))
        }
    }
}

/// The latest hand-over whose giver, object and receiver match `key`.
fn latest(gives: &[[usize; 4]], key: [Option<usize>; 3]) -> Option<[usize; 4]> {
    gives.iter().rev().find(|g| (0..3).all(|i| key[i].is_none_or(|k| g[i] == k))).copied()
}

/// Rooms related by direction among people's moves. Each room has at most
/// one room in each direction, counting stated relations and their
/// inverses, so every question has one answer.
fn relations(rng: &mut Rng, story: &mut Story, turns: usize, events: usize) -> Option<Question> {
    let mut known: Vec<(usize, usize, usize)> = Vec::new();
    let mut facts = Vec::new();
    for turn in 0..turns {
        for _ in 0..events {
            let (p, q, d) = (rng.index(PLACES.len()), rng.index(PLACES.len()), rng.index(DIRECTIONS.len()));
            let new = [(p, q, d), (q, p, d ^ 1)];
            let clash = p == q || known.iter().any(|&(x, y, e)| new.iter().any(|&(nx, ny, nd)| (e == nd && (x == nx || y == ny)) || (x == nx && y == ny)));
            if rng.index(3) == 0 && !clash {
                story.say(rng, turn, &RELATE, &[("{p}", PLACES[p]), ("{d}", DIRECTIONS[d]), ("{q}", PLACES[q])]);
                known.extend(new);
                facts.push((p, q, d, turn));
            } else {
                let a = rng.index(PEOPLE.len());
                story.say(rng, turn, &MOVE, &[("{a}", PEOPLE[a]), ("{p}", PLACES[p])]);
            }
        }
    }
    let &(p, q, d, turn) = facts.get(rng.index(facts.len().max(1)))?;
    let dir = DIRECTIONS[d];
    Some(if rng.index(2) == 0 {
        ([format!("What is {dir} of the {}?", PLACES[q]), format!("Which room lies {dir} of the {}?", PLACES[q])], PLACES[p].into(), vec![turn])
    } else {
        ([format!("What is the {} {dir} of?", PLACES[p]), format!("The {} lies {dir} of which room?", PLACES[p])], PLACES[q].into(), vec![turn])
    })
}
