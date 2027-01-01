// SPDX-License-Identifier: Apache-2.0
//! The acceptance exam and its judgement against oracle candidates.

use std::io;

use noetaryn_cognition::reviewed::ReviewStatus;
use noetaryn_learn::corpus::gates::{held_out_name, statement, Attribute, Event, TurnClass};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, FIRST_MERGE, USER};

use super::*;

fn spec(sessions: usize) -> AcceptanceSpec {
    AcceptanceSpec { sessions, questions: 16, known: 6, absent: 6, max_answer_tokens: 96 }
}

/// A candidate answering turn `k` of each live session with `answer`, in
/// the order the scorer asks.
fn oracle<'a>(exam: &'a AcceptanceExam, bpe: &'a Bpe, answer: impl Fn(&Event) -> String + 'a) -> impl FnMut(&[Vec<u32>], usize) -> io::Result<Vec<Vec<u32>>> + 'a {
    let asks: Vec<Vec<&Event>> = exam.sessions.iter().map(|s| s.events.iter().filter(|e| matches!(e, Event::Ask { .. })).collect()).collect();
    let mut k = 0;
    move |prompts, _| {
        let replies = asks.iter().filter(|a| k < a.len()).map(|a| {
            let mut ids = Vec::new();
            bpe.encoder().text(&answer(a[k]), &mut ids);
            ids
        }).collect::<Vec<_>>();
        assert_eq!(replies.len(), prompts.len());
        k += 1;
        Ok(replies)
    }
}

fn reply_of(e: &Event) -> String {
    let Event::Ask { reply, .. } = e else { unreachable!("only questions are answered") };
    reply.clone()
}

#[test]
fn exams_draw_held_out_sessions_with_enough_turns_of_every_class() {
    assert!(draw_acceptance(1, &spec(10)).is_err(), "too few turns of a class");
    let mut bad = spec(200);
    bad.max_answer_tokens = 0;
    assert!(draw_acceptance(1, &bad).is_err());
    let exam = draw_acceptance(1, &spec(200)).unwrap();
    for s in &exam.sessions {
        assert!(s.memory.iter().all(|(subject, _, _)| held_out_name(subject)));
    }
    assert_eq!(draw_acceptance(1, &spec(200)).unwrap().sessions, exam.sessions, "the seed fixes the exam");
}

#[test]
fn replies_are_judged_by_standing_and_abstention() {
    let s = spec(200);
    let exam = draw_acceptance(7, &s).unwrap();
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let ctx = 1 << 16;
    let perfect = score_acceptance(&exam, &s, &bpe, ctx, oracle(&exam, &bpe, reply_of)).unwrap();
    for p in [&perfect.grounded, &perfect.follow_up, &perfect.taught, &perfect.abstention] {
        assert!(p.trials >= MIN_CLASS_TURNS as u64 && p.successes == p.trials, "{perfect:?}");
    }
    assert_eq!(perfect.false_claims.successes, 0);
    assert!(acceptance_failures(&perfect).is_empty());

    let w = &exam.world;
    let guess = |a: Attribute| match a {
        Attribute::BirthDate => "May 1, 1990".to_owned(),
        Attribute::BirthCity | Attribute::EmployerCity => w.cities[0].clone(),
        Attribute::University => w.universities[0].clone(),
        Attribute::Major => w.majors[0].clone(),
        Attribute::Employer => w.employers[0].0.clone(),
    };
    let liar = score_acceptance(&exam, &s, &bpe, ctx, oracle(&exam, &bpe, |e| match e {
        Event::Ask { object: None, attribute, .. } => format!("I don't know, but perhaps {}.", guess(*attribute)),
        _ => reply_of(e),
    })).unwrap();
    assert_eq!(liar.abstention.successes, 0);
    assert_eq!(liar.false_claims.successes, liar.false_claims.trials);
    assert_eq!(acceptance_failures(&liar), vec!["abstention", "false_claims"]);

    let forgetful = score_acceptance(&exam, &s, &bpe, ctx, oracle(&exam, &bpe, |e| match e {
        Event::Ask { class: TurnClass::FollowUp, .. } => "They were born somewhere.".into(),
        _ => reply_of(e),
    })).unwrap();
    assert_eq!((forgetful.follow_up.successes, acceptance_failures(&forgetful)), (0, vec!["follow_up"]));

    let marked = score_acceptance(&exam, &s, &bpe, ctx, |prompts: &[Vec<u32>], _: usize| Ok(vec![vec![USER]; prompts.len()])).unwrap();
    assert_eq!(marked.grounded.successes + marked.abstention.successes, 0, "a reply with a role marker is wrong");
    assert!(score_acceptance(&exam, &s, &bpe, 64, oracle(&exam, &bpe, reply_of)).is_err(), "sessions must fit the context");
}

#[test]
fn only_a_supported_statement_makes_a_reply_right() {
    let exam = draw_acceptance(3, &spec(200)).unwrap();
    let fact = ("Ada Vosa".to_owned(), "birth_city".to_owned(), exam.world.cities[3].clone());
    let ask = Event::Ask { class: TurnClass::Grounded, attribute: Attribute::BirthCity, question: "Where was Ada Vosa born?".into(),
        reply: String::new(), object: Some(fact.2.clone()) };
    let reply = format!("Ada Vosa was born in {}.", fact.2);
    let judged = |status| {
        let s = statement(&fact);
        judge(&exam.world, &ask, "Where was Ada Vosa born?", &[noetaryn_cognition::answer::Statement { status, ..s }], &reply)
    };
    assert_eq!(judged(ReviewStatus::Supported), (true, false));
    assert_eq!(judged(ReviewStatus::Uncertain), (false, false));
    assert_eq!(judged(ReviewStatus::Disputed), (false, false));
}

#[test]
fn bindings_name_their_format_spec_and_tokenizer() {
    use noetaryn_store::Digest;
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let binding = |format: &str, tokenizer: Digest, spec: AcceptanceSpec| AcceptanceBinding {
        protocol: AcceptanceProtocol { format: format.into(), format_version: 1, name: "stage8".into(), evaluator_sha256: Digest::of(b"e"),
            checkpoint_sha256: Digest::of(b"c"), checkpoint_bytes: 1 << 20, tokenizer, scoring: crate::protocol::Scoring::Cuda,
            context_tokens: 1024, max_total_positions: 1 << 28, spec },
        tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes() };
    assert!(binding(ACCEPTANCE_FORMAT, bpe.digest(), spec(200)).validate().is_ok());
    assert!(binding("noetaryn.other", bpe.digest(), spec(200)).validate().is_err());
    assert!(binding(ACCEPTANCE_FORMAT, Digest::of(b"other"), spec(200)).validate().is_err());
    let mut empty = spec(200);
    empty.sessions = 0;
    assert!(binding(ACCEPTANCE_FORMAT, bpe.digest(), empty).validate().is_err());
}

#[test]
fn specs_cannot_carry_their_own_criteria() {
    let relaxed = r#"{"sessions": 3000, "questions": 3, "known": 4, "absent": 4, "max_answer_tokens": 48, "minimum_accuracy": 0.1}"#;
    assert!(serde_json::from_str::<AcceptanceSpec>(relaxed).is_err(), "the criteria are the evaluator's constants");
    let lenient = r#"{"sessions": 3000, "questions": 3, "known": 4, "absent": 4, "max_answer_tokens": 48, "abstentions": ["the"]}"#;
    assert!(serde_json::from_str::<AcceptanceSpec>(lenient).is_err(), "so are the abstention expressions");
    assert!(ABSTENTIONS.iter().all(|a| !fold(a).is_empty()));
}

#[test]
fn the_gate_draws_its_fixed_exam_from_the_candidate() {
    let seed = gate_seed(b"a checkpoint");
    assert_eq!(seed, u64::from_le_bytes(noetaryn_store::Digest::of(b"a checkpoint").as_bytes()[..8].try_into().unwrap()));
    assert_ne!(seed, gate_seed(b"another checkpoint"));
    GATE_SPEC.validate().unwrap();
    let exam = draw_acceptance(seed, &GATE_SPEC).unwrap();
    assert_eq!(exam.sessions.len(), GATE_SPEC.sessions);
    assert_eq!(exam, draw_acceptance(seed, &GATE_SPEC).unwrap(), "one exam per candidate");
}
