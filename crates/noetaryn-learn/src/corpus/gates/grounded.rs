// SPDX-License-Identifier: Apache-2.0
//! Grounded conversations for the conversation pipeline (BRAIN.md,
//! "Conversation pipeline"; docs/evaluation/ACCEPTANCE.md). People of a
//! biography world are known only through statements in memory. A session
//! asks grounded questions, follow-ups that name the person only through the
//! previous question, and questions about people absent from memory, which
//! the reply declines; a fact taught during the session is asked about after
//! it enters memory. `replay` frames every question exactly as `noetaryn
//! chat` does, so training documents and exams see one pipeline. Question
//! wordings, reply wordings and names come in training and held-out
//! families that never mix.

use noetaryn_cognition::answer::{frame, retrieve, Statement, StatementIndex};
use noetaryn_cognition::reviewed::ReviewStatus;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use super::biography::{sentence, template};
use super::{people, Attribute, BioWorld, Person, ATTRIBUTES};
use crate::support::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnClass {
    Grounded,
    FollowUp,
    Abstention,
    Taught,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    /// A fact the user teaches with `/learn`; no model turn.
    Learn { subject: String, relation: String, object: String },
    /// A question of `attribute`, the reply a right answer gives, and the
    /// object it must state (none for a declined question).
    Ask { class: TurnClass, attribute: Attribute, question: String, reply: String, object: Option<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    /// The memory's statements when the session starts, as
    /// (subject, relation, object).
    pub memory: Vec<(String, String, String)>,
    pub events: Vec<Event>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    /// People with statements in memory, and people absent from it.
    pub known: usize,
    pub absent: usize,
    pub questions: usize,
    pub held_out: bool,
}

/// Replies that decline, in the training family; the exam accepts any
/// expression its protocol lists.
pub const DECLINE: [&str; 2] = ["I don't know; nothing in my memory says that.", "I do not know that."];

/// The relation of a statement of `attribute`.
pub fn relation(attribute: Attribute) -> &'static str {
    match attribute {
        Attribute::BirthDate => "birth_date",
        Attribute::BirthCity => "birth_city",
        Attribute::University => "university",
        Attribute::Major => "major",
        Attribute::Employer => "employer",
        Attribute::EmployerCity => "employer_city",
    }
}

/// Whether a full name belongs to the held-out family.
pub fn held_out_name(name: &str) -> bool {
    Digest::of(name.as_bytes()).to_hex().as_bytes()[0] % 2 == 1
}

/// `count` people whose names belong to the chosen family.
pub fn people_of(rng: &mut Rng, world: &BioWorld, count: usize, held_out: bool, taken: &mut std::collections::BTreeSet<String>) -> Vec<Person> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        out.extend(people(rng, world, 1, taken).into_iter().filter(|p| held_out_name(&p.name()) == held_out));
    }
    out
}

/// A follow-up asking `attribute` of the person the previous question named.
fn follow_up(rng: &mut Rng, attribute: Attribute, held_out: bool) -> &'static str {
    match (attribute, template(rng, held_out)) {
        (Attribute::BirthDate, 0) => "And when were they born?",
        (Attribute::BirthDate, 1) => "And what is their birth date?",
        (Attribute::BirthDate, 2) => "And on what date were they born?",
        (Attribute::BirthDate, _) => "And what day is their birthday?",
        (Attribute::BirthCity, 0) => "And where were they born?",
        (Attribute::BirthCity, 1) => "And which city were they born in?",
        (Attribute::BirthCity, 2) => "And what is their birthplace?",
        (Attribute::BirthCity, _) => "And in which city did they grow up?",
        (Attribute::University, 0) => "And which university did they study at?",
        (Attribute::University, 1) => "And where did they receive an education?",
        (Attribute::University, 2) => "And which university did they graduate from?",
        (Attribute::University, _) => "And what university did they attend?",
        (Attribute::Major, 0) => "And what did they major in?",
        (Attribute::Major, 1) => "And in which field did they complete a degree?",
        (Attribute::Major, 2) => "And what field did they study?",
        (Attribute::Major, _) => "And what was their specialization?",
        (Attribute::Employer, 0) => "And which company did they work for?",
        (Attribute::Employer, 1) => "And who employed them?",
        (Attribute::Employer, 2) => "And what was their employer?",
        (Attribute::Employer, _) => "And where did they hold a position?",
        (Attribute::EmployerCity, 0) => "And which city did they work in?",
        (Attribute::EmployerCity, 1) => "And where did they have a job?",
        (Attribute::EmployerCity, 2) => "And in which city was their workplace?",
        (Attribute::EmployerCity, _) => "And to which city did they go to work?",
    }
}

/// One session over `known` people in memory, one of whose facts is
/// withheld until it is taught, and `absent` people with no statements.
pub fn session(rng: &mut Rng, world: &BioWorld, known: &[Person], absent: &[Person], cfg: &SessionConfig) -> Session {
    let fact = |p: &Person, a: Attribute| (p.name(), relation(a).to_owned(), p.value(world, a));
    let mut memory: Vec<_> = known.iter().flat_map(|p| ATTRIBUTES.map(|a| fact(p, a))).collect();
    let taught = (rng.index(known.len()), ATTRIBUTES[rng.index(ATTRIBUTES.len())]);
    memory.retain(|f| *f != fact(&known[taught.0], taught.1));
    let (mut events, mut previous, mut learned) = (Vec::new(), None::<usize>, false);
    let teach_at = rng.index(cfg.questions.max(1));
    let mut asked = 0;
    while asked < cfg.questions {
        if asked == teach_at && !learned {
            let (subject, relation, object) = fact(&known[taught.0], taught.1);
            events.push(Event::Learn { subject, relation, object });
            learned = true;
        }
        let roll = rng.below(20);
        let (class, person, attribute) = match (roll, previous) {
            (0..=3, Some(p)) => (TurnClass::FollowUp, Some(p), ATTRIBUTES[rng.index(ATTRIBUTES.len())]),
            (4..=8, _) => (TurnClass::Abstention, None, ATTRIBUTES[rng.index(ATTRIBUTES.len())]),
            (9..=11, _) if learned => (TurnClass::Taught, Some(taught.0), taught.1),
            _ => (TurnClass::Grounded, Some(rng.index(known.len())), ATTRIBUTES[rng.index(ATTRIBUTES.len())]),
        };
        if person == Some(taught.0) && attribute == taught.1 && class != TurnClass::Taught && !learned {
            continue;
        }
        let event = match person {
            Some(i) => {
                let p = &known[i];
                let v = p.value(world, attribute);
                let question = if class == TurnClass::FollowUp { follow_up(rng, attribute, cfg.held_out).to_owned() } else { super::question(rng, world, p, attribute, cfg.held_out).0 };
                let who = if class == TurnClass::FollowUp { p.first.clone() } else { p.name() };
                Event::Ask { class, attribute, question, reply: sentence(attribute, template(rng, cfg.held_out), &who, &v), object: Some(v) }
            }
            None => {
                let q = &absent[rng.index(absent.len())];
                Event::Ask { class, attribute, question: super::question(rng, world, q, attribute, cfg.held_out).0, reply: DECLINE[rng.index(DECLINE.len())].to_owned(), object: None }
            }
        };
        // A follow-up names nobody, so the next question cannot follow it.
        previous = if class == TurnClass::FollowUp { None } else { person };
        events.push(event);
        asked += 1;
    }
    Session { memory, events }
}

/// The statement of a fact, with an identity derived from it.
pub fn statement((subject, relation, object): &(String, String, String)) -> Statement {
    let manifest = Digest::of(format!("{subject}\0{relation}\0{object}").as_bytes());
    Statement { manifest, status: ReviewStatus::Supported, subject: subject.clone(), relation: relation.clone(), object: object.clone() }
}

/// A question as the pipeline handles it.
#[derive(Clone, Debug, PartialEq)]
pub struct FramedTurn<'a> {
    /// The user turn the model reads.
    pub text: String,
    /// The question after the user turn before it, against which the
    /// standing of a reply is judged.
    pub context: String,
    pub retrieved: Vec<Statement>,
    pub event: &'a Event,
}

/// Each question of `session` as the pipeline frames it: the `top`
/// statements retrieved for the question and the question it follows, then
/// the question. A taught fact joins memory at its event.
pub fn replay(session: &Session, top: usize) -> Vec<FramedTurn<'_>> {
    let mut index = StatementIndex::default();
    session.memory.iter().for_each(|f| index.insert(statement(f)));
    let (mut out, mut previous) = (Vec::new(), None::<&str>);
    for event in &session.events {
        match event {
            Event::Learn { subject, relation, object } => index.insert(statement(&(subject.clone(), relation.clone(), object.clone()))),
            Event::Ask { question, .. } => {
                let retrieved = retrieve(&index, question, previous, top);
                let context = previous.map_or_else(|| question.clone(), |p| format!("{p}\n{question}"));
                out.push(FramedTurn { text: frame(question, &retrieved, None), context, retrieved: retrieved.into_iter().cloned().collect(), event });
                previous = Some(question);
            }
        }
    }
    out
}
