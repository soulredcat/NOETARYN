// SPDX-License-Identifier: Apache-2.0
//! Synthetic biographies in the form of bioS (Allen-Zhu and Li, "Physics of
//! Language Models: Part 3.1", arXiv:2309.14316), the benchmark of the
//! retrieval and continual-learning gates (docs/research/RETRIEVAL.md and
//! CONTINUAL-LEARNING.md). Each person has a unique full name and six
//! attributes: birth date, birth city, university, major, employer and the
//! employer's city, which the employer determines. Names, cities,
//! universities and employers are invented, so no item names a real entity.
//! A biography states every attribute once, in a template of that attribute,
//! optionally in shuffled order and with the full name in every sentence;
//! questions ask one attribute. Half of each attribute's templates and
//! question forms train, the rest are held out.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

/// The attributes of a person, in biography order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Attribute {
    BirthDate,
    BirthCity,
    University,
    Major,
    Employer,
    EmployerCity,
}

pub const ATTRIBUTES: [Attribute; 6] = [Attribute::BirthDate, Attribute::BirthCity, Attribute::University, Attribute::Major, Attribute::Employer, Attribute::EmployerCity];

/// The values people draw their attributes from; bioS's sizes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BioWorld {
    pub cities: Vec<String>,
    pub universities: Vec<String>,
    pub majors: Vec<String>,
    /// Each employer with the index of its city.
    pub employers: Vec<(String, usize)>,
}

/// A person, attributes by index into the world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Person {
    pub first: String,
    pub last: String,
    pub birth: (u16, u8, u8),
    pub city: usize,
    pub university: usize,
    pub major: usize,
    pub employer: usize,
}

/// How a biography or question is worded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wording {
    pub held_out: bool,
    pub shuffled: bool,
    pub full_name: bool,
}

const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const FIELDS: [&str; 20] = [
    "mathematics", "physics", "chemistry", "biology", "geology", "astronomy", "economics", "history", "linguistics", "philosophy",
    "architecture", "agronomy", "statistics", "music", "medicine", "law", "sociology", "ecology", "engineering", "education",
];
const LEVELS: [&str; 5] = ["applied", "theoretical", "computational", "historical", "comparative"];

/// A pronounceable invented word of two or three syllables, capitalized.
fn word(rng: &mut Rng) -> String {
    const ONSETS: [&str; 18] = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "th", "br", "kr", "st"];
    const VOWELS: [&str; 7] = ["a", "e", "i", "o", "u", "ai", "ou"];
    let syllables = 2 + rng.below(2);
    let w: String = (0..syllables).map(|_| format!("{}{}", ONSETS[rng.index(ONSETS.len())], VOWELS[rng.index(VOWELS.len())])).collect();
    let mut c = w.chars();
    c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
}

/// `n` distinct values made by `make`.
fn distinct(rng: &mut Rng, n: usize, mut make: impl FnMut(&mut Rng) -> String) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let v = make(rng);
        if seen.insert(v.clone()) {
            out.push(v);
        }
    }
    out
}

pub fn bio_world(rng: &mut Rng) -> BioWorld {
    let cities = distinct(rng, 200, word);
    let universities = distinct(rng, 300, |r| {
        let w = word(r);
        if r.chance(0.5) {
            format!("the University of {w}")
        } else {
            format!("{w} Institute of Technology")
        }
    });
    let majors = distinct(rng, 100, |r| format!("{} {}", LEVELS[r.index(LEVELS.len())], FIELDS[r.index(FIELDS.len())]));
    let names = distinct(rng, 263, |r| format!("{} {}", word(r), ["Works", "Group", "Systems", "Holdings", "Laboratories"][r.index(5)]));
    let employers = names.into_iter().map(|n| (n, rng.index(cities.len()))).collect();
    BioWorld { cities, universities, majors, employers }
}

/// `count` people with full names unused in `taken`, which they join.
pub fn people(rng: &mut Rng, world: &BioWorld, count: usize, taken: &mut BTreeSet<String>) -> Vec<Person> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let (first, last) = (word(rng), word(rng));
        if !taken.insert(format!("{first} {last}")) {
            continue;
        }
        let birth = (rng.range(1900, 2099) as u16, rng.range(1, 12) as u8, rng.range(1, 28) as u8);
        out.push(Person { first, last, birth, city: rng.index(world.cities.len()), university: rng.index(world.universities.len()), major: rng.index(world.majors.len()), employer: rng.index(world.employers.len()) });
    }
    out
}

impl Person {
    pub fn name(&self) -> String {
        format!("{} {}", self.first, self.last)
    }

    /// The answer to a question of `attribute`.
    pub fn value(&self, world: &BioWorld, attribute: Attribute) -> String {
        match attribute {
            Attribute::BirthDate => format!("{} {}, {}", MONTHS[self.birth.1 as usize - 1], self.birth.2, self.birth.0),
            Attribute::BirthCity => world.cities[self.city].clone(),
            Attribute::University => world.universities[self.university].clone(),
            Attribute::Major => world.majors[self.major].clone(),
            Attribute::Employer => world.employers[self.employer].0.clone(),
            Attribute::EmployerCity => world.cities[world.employers[self.employer].1].clone(),
        }
    }
}

/// One sentence stating `attribute` of the person called `who`, by template.
pub(super) fn sentence(attribute: Attribute, template: usize, who: &str, v: &str) -> String {
    match (attribute, template) {
        (Attribute::BirthDate, 0) => format!("{who} was born on {v}."),
        (Attribute::BirthDate, 1) => format!("{who} came into this world on {v}."),
        (Attribute::BirthDate, 2) => format!("The birthday of {who} is {v}."),
        (Attribute::BirthDate, _) => format!("{who} celebrates a birthday every year on the date of {v}."),
        (Attribute::BirthCity, 0) => format!("{who} was born in {v}."),
        (Attribute::BirthCity, 1) => format!("{who} spent the first years of life in {v}."),
        (Attribute::BirthCity, 2) => format!("The birthplace of {who} is {v}."),
        (Attribute::BirthCity, _) => format!("{who} grew up in {v}, the city of their birth."),
        (Attribute::University, 0) => format!("{who} studied at {v}."),
        (Attribute::University, 1) => format!("{who} received an education at {v}."),
        (Attribute::University, 2) => format!("{who} is a graduate of {v}."),
        (Attribute::University, _) => format!("The university {who} attended was {v}."),
        (Attribute::Major, 0) => format!("{who} majored in {v}."),
        (Attribute::Major, 1) => format!("{who} completed a degree in {v}."),
        (Attribute::Major, 2) => format!("The field {who} studied was {v}."),
        (Attribute::Major, _) => format!("{who} specialized in {v} as a student."),
        (Attribute::Employer, 0) => format!("{who} worked for {v}."),
        (Attribute::Employer, 1) => format!("{who} was employed by {v}."),
        (Attribute::Employer, 2) => format!("The employer of {who} was {v}."),
        (Attribute::Employer, _) => format!("{who} held a position at {v}."),
        (Attribute::EmployerCity, 0) => format!("{who} worked in {v}."),
        (Attribute::EmployerCity, 1) => format!("{who} had a job in {v}."),
        (Attribute::EmployerCity, 2) => format!("The workplace of {who} was in {v}."),
        (Attribute::EmployerCity, _) => format!("{who} went to work in the city of {v}."),
    }
}

/// A template index: training 0 and 1, held out 2 and 3.
pub(super) fn template(rng: &mut Rng, held_out: bool) -> usize {
    rng.index(2) + if held_out { 2 } else { 0 }
}

/// A biography stating each attribute once.
pub fn biography(rng: &mut Rng, world: &BioWorld, p: &Person, wording: Wording) -> String {
    biography_of(rng, world, p, wording, &ATTRIBUTES)
}

/// A biography stating each of `attributes` once, in that order unless
/// shuffled. Without the employer's city, the work city is reached only
/// through an employer record: two-hop composition over stored records.
pub fn biography_of(rng: &mut Rng, world: &BioWorld, p: &Person, wording: Wording, attributes: &[Attribute]) -> String {
    let mut order = attributes.to_vec();
    if wording.shuffled {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.index(i + 1));
        }
    }
    let name = p.name();
    let sentences: Vec<String> = order
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let who = if i == 0 || wording.full_name { name.as_str() } else { p.first.as_str() };
            sentence(a, template(rng, wording.held_out), who, &p.value(world, a))
        })
        .collect();
    sentences.join(" ")
}

/// A record of employer `e`'s city, in a training or held-out wording.
pub fn employer_record(rng: &mut Rng, world: &BioWorld, e: usize, held_out: bool) -> String {
    let (name, city) = (&world.employers[e].0, &world.cities[world.employers[e].1]);
    match template(rng, held_out) {
        0 => format!("{name} is based in {city}."),
        1 => format!("{name} has its headquarters in {city}."),
        2 => format!("The offices of {name} are in {city}."),
        _ => format!("{city} is the home of {name}."),
    }
}

/// A question of `attribute` and its answer.
pub fn question(rng: &mut Rng, world: &BioWorld, p: &Person, attribute: Attribute, held_out: bool) -> (String, String) {
    let n = p.name();
    let q = match (attribute, template(rng, held_out)) {
        (Attribute::BirthDate, 0) => format!("What is the birth date of {n}?"),
        (Attribute::BirthDate, 1) => format!("When was {n} born?"),
        (Attribute::BirthDate, 2) => format!("On what date was {n} born?"),
        (Attribute::BirthDate, _) => format!("What day is the birthday of {n}?"),
        (Attribute::BirthCity, 0) => format!("Which city was {n} born in?"),
        (Attribute::BirthCity, 1) => format!("Where was {n} born?"),
        (Attribute::BirthCity, 2) => format!("What is the birthplace of {n}?"),
        (Attribute::BirthCity, _) => format!("In which city did {n} grow up?"),
        (Attribute::University, 0) => format!("Which university did {n} study at?"),
        (Attribute::University, 1) => format!("Where did {n} receive an education?"),
        (Attribute::University, 2) => format!("Which university did {n} graduate from?"),
        (Attribute::University, _) => format!("What university did {n} attend?"),
        (Attribute::Major, 0) => format!("What did {n} major in?"),
        (Attribute::Major, 1) => format!("In which field did {n} complete a degree?"),
        (Attribute::Major, 2) => format!("What field did {n} study?"),
        (Attribute::Major, _) => format!("What was the specialization of {n}?"),
        (Attribute::Employer, 0) => format!("Which company did {n} work for?"),
        (Attribute::Employer, 1) => format!("Who employed {n}?"),
        (Attribute::Employer, 2) => format!("What was the employer of {n}?"),
        (Attribute::Employer, _) => format!("Where did {n} hold a position?"),
        (Attribute::EmployerCity, 0) => format!("Which city did {n} work in?"),
        (Attribute::EmployerCity, 1) => format!("Where did {n} have a job?"),
        (Attribute::EmployerCity, 2) => format!("In which city was the workplace of {n}?"),
        (Attribute::EmployerCity, _) => format!("To which city did {n} go to work?"),
    };
    (q, p.value(world, attribute))
}
