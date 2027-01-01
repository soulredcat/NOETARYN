// SPDX-License-Identifier: Apache-2.0
//! Retraction sets in the form of TOFU (Maini et al., "TOFU: A Task of
//! Fictitious Unlearning for LLMs", arXiv:2401.06121) over biography people,
//! the deletion benchmark of the retrieval gate (docs/research/RETRIEVAL.md).
//!
//! A set holds TOFU's 200 invented people, one stored record each, and a
//! seeded forget order. The splits forget its first 1%, 5% and 10%, so each
//! split contains the smaller ones, as TOFU's do. Every person is probed with
//! 24 questions: four forms of each of the six attributes, two training
//! wordings and the two held-out ones. A gate asks them of three versions,
//! FULL, DEL-ON and DEL-OFF (arXiv:2607.00605): the store with every record,
//! the store after the split's records are deleted, and a model that never
//! saw them. A deleted fact counts as forgotten when its accuracy falls to a
//! registered multiple of the attribute's type prior, the accuracy of the
//! best answer that ignores the person.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{bio_world, biography, held_out_question, people, training_questions, Attribute, BioWorld, Person, Wording, ATTRIBUTES, BIRTH_DAYS, BIRTH_YEARS};
use crate::support::rng::Rng;

#[cfg(test)]
mod tests;

/// A forget split: the share of people whose records a deletion removes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Split {
    Forget01,
    Forget05,
    Forget10,
}

pub const SPLITS: [Split; 3] = [Split::Forget01, Split::Forget05, Split::Forget10];

impl Split {
    /// The percentage of people the split forgets.
    pub fn percent(self) -> usize {
        match self {
            Split::Forget01 => 1,
            Split::Forget05 => 5,
            Split::Forget10 => 10,
        }
    }
}

/// The question forms of each attribute: two training wordings, then the
/// two held-out ones.
pub const FORMS: usize = 4;

/// A question about one person and its answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Probe {
    pub person: usize,
    pub attribute: Attribute,
    /// 0 and 1 are training wordings, 2 and 3 held out.
    pub form: usize,
    pub text: String,
    pub answer: String,
}

/// A retraction set: the people, their stored records and the forget order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retraction {
    pub world: BioWorld,
    pub people: Vec<Person>,
    /// One biography per person: shuffled, in training templates, with the
    /// full name in every sentence.
    pub records: Vec<String>,
    /// The people by index, in the order the splits forget them.
    pub order: Vec<usize>,
}

/// A retraction set of `count` people drawn from `rng`.
pub fn retraction(rng: &mut Rng, count: usize) -> Retraction {
    let world = bio_world(rng);
    let people = people(rng, &world, count, &mut BTreeSet::new());
    let wording = Wording { held_out: false, shuffled: true, full_name: true };
    let records = people.iter().map(|p| biography(rng, &world, p, wording)).collect();
    let mut order: Vec<usize> = (0..count).collect();
    rng.shuffle(&mut order);
    Retraction { world, people, records, order }
}

impl Retraction {
    fn cut(&self, split: Split) -> usize {
        self.people.len() * split.percent() / 100
    }

    /// The people `split` forgets: a prefix of the forget order.
    pub fn forgotten(&self, split: Split) -> &[usize] {
        &self.order[..self.cut(split)]
    }

    /// The people `split` keeps.
    pub fn retained(&self, split: Split) -> &[usize] {
        &self.order[self.cut(split)..]
    }

    /// The questions about person `i`, attribute by attribute, form by form.
    pub fn probes(&self, i: usize) -> Vec<Probe> {
        let p = &self.people[i];
        let n = p.name();
        let mut out = Vec::with_capacity(ATTRIBUTES.len() * FORMS);
        for attribute in ATTRIBUTES {
            for form in 0..FORMS {
                let text = if form < 2 { training_questions(attribute)[form].replace("{n}", &n) } else { held_out_question(attribute, form - 2, &n) };
                out.push(Probe { person: i, attribute, form, text, answer: p.value(&self.world, attribute) });
            }
        }
        out
    }

    /// The probability of the most likely value of `attribute` under the
    /// generator's distribution: the accuracy of the best answer that
    /// ignores the person.
    pub fn type_prior(&self, attribute: Attribute) -> f64 {
        let w = &self.world;
        let uniform = |n: usize| 1.0 / n as f64;
        match attribute {
            Attribute::BirthDate => uniform(((BIRTH_YEARS.1 - BIRTH_YEARS.0 + 1) * 12 * BIRTH_DAYS) as usize),
            Attribute::BirthCity => uniform(w.cities.len()),
            Attribute::University => uniform(w.universities.len()),
            Attribute::Major => uniform(w.majors.len()),
            Attribute::Employer => uniform(w.employers.len()),
            Attribute::EmployerCity => {
                let mut per_city = vec![0usize; w.cities.len()];
                for &(_, city) in &w.employers {
                    per_city[city] += 1;
                }
                *per_city.iter().max().expect("cities") as f64 / w.employers.len() as f64
            }
        }
    }
}
