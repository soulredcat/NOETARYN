// SPDX-License-Identifier: Apache-2.0
//! The training family's question wordings (docs/experiments/b1/B1-GROUNDED-2.md).
//! A model that sees two wordings per attribute learns the wordings, not the
//! attribute; many paraphrases let it learn which statement a question asks
//! for (Allen-Zhu and Li, arXiv:2309.14316). The held-out family stays the
//! two wordings of `question` and `follow_up` that exams use, and no
//! training wording uses a word of [`HELD_OUT_WORDS`], so an exam still
//! measures generalization to words the questions of training never held.
//!
//! Each wording of a hand-written family belongs to one attribute, so its
//! frame alone can tell a model which statement is asked. Composed wordings
//! (docs/experiments/b1/B1-GROUNDED-4.md) put every frame with every
//! attribute's nouns, so only the noun does; they hold no word the
//! hand-written family does not.

use crate::support::rng::Rng;

use super::Attribute;

/// Frames of the composed questions: `{x}` is a noun of the attribute.
pub const QUESTION_FRAMES: [&str; 8] = [
    "What is the {x} of {n}?", "Do you know the {x} of {n}?", "Can you tell me the {x} of {n}?", "Tell me the {x} of {n}.",
    "What does memory say about the {x} of {n}?", "Name the {x} of {n}.", "What is known about the {x} of {n}?", "What {x} is recorded for {n}?",
];

/// Frames of the composed follow-ups.
pub const FOLLOW_UP_FRAMES: [&str; 4] = ["And what is their {x}?", "And do you know their {x}?", "And what about their {x}?", "And can you tell me their {x}?"];

/// The nouns that name `attribute` in composed wordings.
pub fn nouns(attribute: Attribute) -> &'static [&'static str] {
    match attribute {
        Attribute::BirthDate => &["birth date", "date of birth"],
        Attribute::BirthCity => &["city of birth", "birth city", "hometown"],
        Attribute::University => &["university", "alma mater", "college"],
        Attribute::Major => &["major", "field of study", "academic discipline", "course of study", "degree subject"],
        Attribute::Employer => &["company", "firm", "organization"],
        Attribute::EmployerCity => &["city of work", "city of employment"],
    }
}

/// Every composed wording of `attribute` in `frames`.
pub fn composed(frames: &[&str], attribute: Attribute) -> Vec<String> {
    frames.iter().flat_map(|f| nouns(attribute).iter().map(move |x| f.replace("{x}", x))).collect()
}

/// A training question of `attribute`: a hand-written or a composed
/// wording with equal probability, each drawn uniformly.
pub fn training_question(rng: &mut Rng, attribute: Attribute) -> String {
    draw(rng, training_questions(attribute), &QUESTION_FRAMES, attribute)
}

/// A training follow-up of `attribute`, drawn as [`training_question`].
pub fn training_follow_up(rng: &mut Rng, attribute: Attribute) -> String {
    draw(rng, training_follow_ups(attribute), &FOLLOW_UP_FRAMES, attribute)
}

fn draw(rng: &mut Rng, written: &[&str], frames: &[&str], attribute: Attribute) -> String {
    if rng.chance(0.5) {
        return written[rng.index(written.len())].to_owned();
    }
    let x = nouns(attribute);
    frames[rng.index(frames.len())].replace("{x}", x[rng.index(x.len())])
}

/// Words of the held-out wordings that no training wording of the original
/// family used, with their inflections. Training wordings never contain
/// them.
pub const HELD_OUT_WORDS: [&str; 28] = [
    "day", "days", "birthday", "birthdays", "birthplace", "grow", "grew", "grown", "growing", "graduate", "graduated", "graduating",
    "attend", "attended", "attending", "specialization", "specialize", "specialized", "employer", "hold", "held", "holding", "position",
    "workplace", "go", "went", "gone", "going",
];

/// Questions of `attribute` in the training family; `{n}` is the person's
/// full name.
pub fn training_questions(attribute: Attribute) -> &'static [&'static str] {
    match attribute {
        Attribute::BirthDate => &[
            "What is the birth date of {n}?", "When was {n} born?", "What is {n}'s date of birth?", "Can you tell me when {n} was born?",
            "Do you know the birth date of {n}?", "What date of birth is recorded for {n}?", "When did {n} come into the world?",
            "Give the birth date of {n}.", "In which year, month and date was {n} born?", "What does memory say about when {n} was born?",
            "Tell me {n}'s date of birth.", "What is known about the birth date of {n}?",
        ],
        Attribute::BirthCity => &[
            "Which city was {n} born in?", "Where was {n} born?", "What city is {n} from originally?", "In what city was {n} born?",
            "Where is {n} originally from?", "What is the city of birth of {n}?", "Which city is the hometown of {n}?",
            "Can you tell me where {n} was born?", "In which town did {n} come into the world?", "Do you know the birth city of {n}?",
            "What does memory say about where {n} was born?", "Name the city where {n} was born.",
        ],
        Attribute::University => &[
            "Which university did {n} study at?", "Where did {n} receive an education?", "What school was {n} educated at?",
            "Where did {n} earn a degree?", "Which institution educated {n}?", "What is the alma mater of {n}?",
            "At which university was {n} a student?", "Which college did {n} enroll in?", "Can you tell me which university {n} studied at?",
            "Do you know the university of {n}?", "Where was {n} a university student?", "Name the university where {n} studied.",
        ],
        Attribute::Major => &[
            "What did {n} major in?", "In which field did {n} complete a degree?", "What was the major of {n}?",
            "Which academic discipline did {n} major in?", "What degree subject did {n} choose?", "What area of study was {n}'s major?",
            "Can you tell me what {n} majored in?", "What is {n}'s academic major?", "Which subject was {n}'s degree in?",
            "Do you know the major of {n}?", "Name the discipline in which {n} took a degree.", "What was {n}'s course of study?",
        ],
        Attribute::Employer => &[
            "Which company did {n} work for?", "Who employed {n}?", "For which company did {n} work?", "What organization did {n} work for?",
            "Which firm was {n} employed by?", "Who did {n} work for?", "What company was {n} on the staff of?",
            "Can you tell me which company employed {n}?", "Which business hired {n}?", "Do you know the company of {n}?",
            "Name the company that employed {n}.", "At which company did {n} have a career?",
        ],
        Attribute::EmployerCity => &[
            "Which city did {n} work in?", "Where did {n} have a job?", "In what city did {n} work?", "In which city was {n} employed?",
            "Which city was the job of {n} in?", "In which city did {n} earn a living?", "Can you tell me which city {n} worked in?",
            "Which city was {n}'s office in?", "Do you know the city where {n} worked?", "Name the city where {n} was employed.",
            "What is the city of {n}'s job?", "In which city did {n} have employment?",
        ],
    }
}

/// Follow-ups of `attribute` in the training family; each refers back to
/// the person of the previous question by a pronoun.
pub fn training_follow_ups(attribute: Attribute) -> &'static [&'static str] {
    match attribute {
        Attribute::BirthDate => &[
            "And when were they born?", "And what is their birth date?", "And what is their date of birth?",
            "And when did they come into the world?", "And do you know their birth date?", "And can you tell me when they were born?",
        ],
        Attribute::BirthCity => &[
            "And where were they born?", "And which city were they born in?", "And where are they originally from?",
            "And what is their city of birth?", "And which city is their hometown?", "And do you know where they were born?",
        ],
        Attribute::University => &[
            "And which university did they study at?", "And where did they receive an education?", "And what is their alma mater?",
            "And which institution educated them?", "And where did they earn a degree?", "And which college did they enroll in?",
        ],
        Attribute::Major => &[
            "And what did they major in?", "And in which field did they complete a degree?", "And what was their major?",
            "And which discipline did they major in?", "And what was their course of study?", "And which subject was their degree in?",
        ],
        Attribute::Employer => &[
            "And which company did they work for?", "And who employed them?", "And what organization did they work for?",
            "And which firm employed them?", "And who did they work for?", "And which business hired them?",
        ],
        Attribute::EmployerCity => &[
            "And which city did they work in?", "And where did they have a job?", "And in which city were they employed?",
            "And which city was their office in?", "And in which city did they earn a living?", "And do you know the city where they worked?",
        ],
    }
}
