// SPDX-License-Identifier: Apache-2.0
//! Goal-oriented dialogue in the form of the bAbI dialog tasks (Bordes,
//! Boureau and Weston, 2017, arXiv:1605.07683), trained from scratch: a
//! user books a restaurant table and every system response follows from
//! the dialogue so far. The domain words and the wording are this
//! generator's own.
//!
//! - **Call:** the system asks for each missing slot in a fixed order
//!   (cuisine, district, party, price), then issues the API call.
//! - **Update:** after the call the user changes one or two slots; the
//!   system asks whether anything else changes, then calls again.
//! - **Options:** the call returns restaurants as facts; the system offers
//!   them from the highest rating down until the user accepts one.
//! - **Information:** after booking, the user asks for the phone number or
//!   the address of the booked restaurant.
//! - **Full:** all four in one dialogue.
//!
//! User utterances have two training and two held-out wordings; system
//! responses have one, so they can be scored exactly.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

pub const CUISINES: [&str; 6] = ["italian", "indian", "french", "thai", "spanish", "korean"];
pub const DISTRICTS: [&str; 6] = ["north", "east", "centre", "station", "riverside", "market"];
pub const PARTY: [u32; 5] = [2, 3, 4, 6, 8];
pub const PRICES: [&str; 3] = ["cheap", "moderate", "expensive"];
pub const ASK: [&str; 4] = ["Which cuisine would you like?", "Which district should it be in?", "How many people will be dining?", "Which price range would you like?"];
pub const ANYTHING_ELSE: &str = "Is there anything else to change?";
pub const BOOKED: &str = "Your table is booked.";

const OPENING: [&str; 4] = ["I would like to book a table", "Could you reserve a table for me", "Please find me a table", "I want to reserve a table"];
const ANSWER: [&str; 4] = ["{}, please.", "Make it {}.", "I'd prefer {}.", "{} would be good."];
const CHANGE: [&str; 4] = ["Actually, change it to {}.", "Actually, make that {}.", "Actually, I'd rather have {}.", "Actually, switch to {}."];
const DONE: [&str; 4] = ["No, that is all.", "No, that is all, thanks.", "Nothing else, that is all.", "That is all I need."];
const REJECT: [&str; 4] = ["No, something else.", "Do you have something else?", "I'd like something else.", "Something else, please."];
const ACCEPT: [&str; 4] = ["That one is fine.", "That sounds fine.", "Fine, book it.", "It is fine with me."];
const PHONE: [&str; 4] = ["What is the phone number?", "Can I have the phone number?", "May I get the phone number?", "Tell me the phone number."];
const ADDRESS: [&str; 4] = ["What is the address?", "Can I have the address?", "May I get the address?", "Tell me the address."];
const ADJECTIVES: [&str; 6] = ["blue", "golden", "quiet", "old", "little", "green"];
const NOUNS: [&str; 6] = ["lantern", "garden", "kettle", "olive", "door", "window"];
const STREETS: [&str; 4] = ["elm", "birch", "cedar", "maple"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DialogueTask {
    Call,
    Update,
    Options,
    Information,
    Full,
}

pub const DIALOGUE_TASKS: [DialogueTask; 5] = [DialogueTask::Call, DialogueTask::Update, DialogueTask::Options, DialogueTask::Information, DialogueTask::Full];

/// Facts the system received, the user's utterance (if any), and the
/// response that must follow.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exchange {
    pub facts: Vec<String>,
    pub user: Option<String>,
    pub response: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dialogue {
    pub task: DialogueTask,
    pub exchanges: Vec<Exchange>,
}

/// How a slot's value is said.
pub fn slot_phrase(slot: usize, goal: &[usize; 4]) -> String {
    match slot {
        0 => format!("{} food", CUISINES[goal[0]]),
        1 => format!("the {} district", DISTRICTS[goal[1]]),
        2 => format!("{} people", PARTY[goal[2]]),
        _ => format!("a {} price range", PRICES[goal[3]]),
    }
}

pub fn api_call(goal: &[usize; 4]) -> String {
    format!("api_call {} {} {} {}", CUISINES[goal[0]], DISTRICTS[goal[1]], PARTY[goal[2]], PRICES[goal[3]])
}

pub fn dialogue(rng: &mut Rng, task: DialogueTask, held_out: bool) -> Dialogue {
    use DialogueTask::*;
    let pick = |rng: &mut Rng, list: &[&'static str; 4]| list[2 * usize::from(held_out) + rng.below(2) as usize];
    let say = |rng: &mut Rng, list: &[&'static str; 4], phrase: &str| pick(rng, list).replace("{}", phrase);
    let sizes = [CUISINES.len(), DISTRICTS.len(), PARTY.len(), PRICES.len()];
    let mut goal: [usize; 4] = std::array::from_fn(|s| rng.below(sizes[s] as u64) as usize);
    let mut known: [bool; 4] = std::array::from_fn(|_| matches!(task, Options | Information) || rng.below(2) == 0);
    let connectors = ["with {}", "in {}", "for {}", "in {}"];
    let mut user = pick(rng, &OPENING).to_string();
    for s in (0..4).filter(|&s| known[s]) {
        user += &format!(" {}", connectors[s].replace("{}", &slot_phrase(s, &goal)));
    }
    user.push('.');
    let mut exchanges = Vec::new();
    let mut push = |facts: Vec<String>, user: Option<String>, response: String| exchanges.push(Exchange { facts, user, response });
    loop {
        match (0..4).find(|&s| !known[s]) {
            Some(s) => {
                push(Vec::new(), Some(user), ASK[s].to_string());
                user = say(rng, &ANSWER, &slot_phrase(s, &goal));
                known[s] = true;
            }
            None => break push(Vec::new(), Some(user), api_call(&goal)),
        }
    }
    if matches!(task, Update | Full) {
        for _ in 0..1 + rng.below(2) {
            let s = rng.below(4) as usize;
            goal[s] = (goal[s] + 1 + rng.below(sizes[s] as u64 - 1) as usize) % sizes[s];
            push(Vec::new(), Some(say(rng, &CHANGE, &slot_phrase(s, &goal))), ANYTHING_ELSE.to_string());
        }
        push(Vec::new(), Some(pick(rng, &DONE).to_string()), api_call(&goal));
    }
    if matches!(task, Options | Information | Full) {
        let k = 2 + rng.below(3) as usize;
        let mut names: Vec<String> = ADJECTIVES.iter().flat_map(|a| NOUNS.iter().map(move |n| format!("the {a} {n}"))).collect();
        rng.shuffle(&mut names);
        let mut ratings: Vec<u64> = (1..=9).collect();
        rng.shuffle(&mut ratings);
        let mut places: Vec<(u64, String, String, String)> = (0..k)
            .map(|i| (ratings[i], names[i].clone(), format!("555-{:04}", rng.below(10_000)), format!("{} {} street", 1 + rng.below(99), STREETS[rng.below(4) as usize])))
            .collect();
        let mut facts: Vec<String> = places.iter().flat_map(|(r, n, p, a)| [format!("{n} rating {r}"), format!("{n} phone {p}"), format!("{n} address {a}")]).collect();
        rng.shuffle(&mut facts);
        places.sort_by_key(|p| std::cmp::Reverse(p.0));
        let offer = |i: usize| format!("How about {}?", places[i].1);
        push(facts, None, offer(0));
        let rejected = rng.below(k as u64) as usize;
        for i in 1..=rejected {
            push(Vec::new(), Some(pick(rng, &REJECT).to_string()), offer(i));
        }
        push(Vec::new(), Some(pick(rng, &ACCEPT).to_string()), BOOKED.to_string());
        if matches!(task, Information | Full) {
            let first = rng.below(2) == 0;
            for ask_phone in if rng.below(2) == 0 { vec![first] } else { vec![first, !first] } {
                let (_, _, phone, address) = &places[rejected];
                let (question, response) = if ask_phone { (&PHONE, format!("The phone number is {phone}.")) } else { (&ADDRESS, format!("The address is {address}.")) };
                push(Vec::new(), Some(pick(rng, question).to_string()), response);
            }
        }
    }
    Dialogue { task, exchanges }
}
