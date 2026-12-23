// SPDX-License-Identifier: Apache-2.0
//! The standing of replies: exact arithmetic, statement retrieval and
//! grounding.

use noetaryn_cognition::answer::{arithmetic, assess, exchanges, grounded, render, retrieve, stated_value, ExchangeIndex, Standing, Statement, StatementIndex};
use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_cognition::reviewed::ReviewStatus;
use noetaryn_store::Digest;
use noetaryn_verify::arith::Undecided;
use noetaryn_verify::time::Interval;

fn value(question: &str) -> Option<String> {
    arithmetic(question).map(|a| a.value.map(|v| render(&v)).unwrap_or_else(|e| format!("{e:?}")))
}

#[test]
fn questions_hold_at_most_one_expression_valued_exactly() {
    for (question, want) in [
        ("What is 17 * 23?", Some("391")),
        ("what is 12 plus 30 divided by 6", Some("17")),
        ("Compute (2 + 3) × 4, please.", Some("20")),
        ("And 7 / 2?", Some("7/2")),
        ("3.5 minus 1.25", Some("9/4")),
        ("-4 * -2", Some("8")),
        ("How much is 9 multiplied by 8?", Some("72")),
        ("10 / 0", Some("DivisionByZero")),
        ("Who wrote 1984?", None),
        ("Is 2 + 2 more than 1 + 1?", None),
        ("Split 12 divided into 3 parts", None),
        ("What is 5 +?", None),
    ] {
        assert_eq!(value(question).as_deref(), want, "{question}");
    }
    let deep = format!("{}1 + 1{}", "(".repeat(40), ")".repeat(40));
    assert_eq!(value(&deep), None);
    assert_eq!(arithmetic("10 / 0").unwrap().value, Err(Undecided::DivisionByZero));
}

#[test]
fn replies_state_their_last_value() {
    for (reply, want) in [("The answer is 391.", Some("391")), ("17 times 23 is 391", Some("391")), ("It is 7/2", Some("7/2")), ("It is -5", Some("-5")), ("3 - 5", Some("5")), ("No idea.", None)] {
        assert_eq!(stated_value(reply).map(|v| render(&v)).as_deref(), want, "{reply}");
    }
}

fn statement(name: &str, status: ReviewStatus, subject: &str, relation: &str, object: &str) -> Statement {
    Statement { manifest: Digest::of(name.as_bytes()), status, subject: subject.into(), relation: relation.into(), object: object.into(), validity: Interval::ALWAYS }
}

#[test]
fn a_question_is_answered_from_what_holds_when_it_is_asked() {
    let held = |name: &str, object: &str, from: Option<u64>, until: Option<u64>| Statement {
        validity: Interval::of_unix_ms(from, until).unwrap(),
        ..statement(name, ReviewStatus::Supported, "Ada Vosa", "employer", object)
    };
    let mut index = StatementIndex::default();
    for s in [held("old", "Kestrel Works", None, Some(1_000)), held("now", "Harbor Labs", Some(1_000), None), held("next", "Mira Systems", Some(5_000), None)] {
        index.insert(s);
    }
    let held_at = |top: usize, at: i64| {
        let mut objects: Vec<&str> = retrieve(&index, "Where does Ada Vosa work?", None, top, at).iter().map(|s| s.object.as_str()).collect();
        objects.sort_unstable();
        objects
    };
    assert_eq!(held_at(4, 999), ["Kestrel Works"]);
    assert_eq!(held_at(4, 1_000), ["Harbor Labs"], "validity is half-open");
    assert_eq!(held_at(4, 6_000), ["Harbor Labs", "Mira Systems"]);
    // The bound counts statements that hold, whatever ranks above them.
    assert_eq!(held_at(1, 999), ["Kestrel Works"]);
    assert_eq!(held_at(1, 3_000), ["Harbor Labs"]);
}

#[test]
fn statements_rank_by_shared_words_and_ground_replies_that_state_them() {
    let ada = statement("ada", ReviewStatus::Supported, "Ada Lovelace", "birth_place", "London");
    let alan = statement("alan", ReviewStatus::Supported, "Alan Turing", "birth_place", "Maida Vale");
    let paris = statement("paris", ReviewStatus::Supported, "Paris", "capital_of", "France");
    let mut index = StatementIndex::default();
    for s in [&ada, &alan, &paris] {
        index.insert(s.clone());
    }
    let first = |query: &str| index.search(query, 1).first().map(|h| h.0.manifest);
    assert_eq!(first("What was the birth place of Ada Lovelace?"), Some(ada.manifest));
    assert_eq!(first("Where was Alan Turing born?"), Some(alan.manifest));
    assert_eq!(index.search("Lovelace Turing France", 5).len(), 3);
    assert!(index.search("weather tomorrow", 5).is_empty());
    assert!(index.remove(&alan.manifest) && !index.remove(&alan.manifest));
    assert_eq!(index.len(), 2);
    let question = "Where was Ada Lovelace born?";
    assert!(grounded(&ada, question, "She was born in London."));
    assert!(!grounded(&ada, question, "She was born in Paris."));
    assert!(!grounded(&ada, "Where was he born?", "In London."));
    assert!(!grounded(&alan, "Where was Alan Turing born?", "In Maida."));
}

#[test]
fn standing_comes_from_the_exact_engine_or_the_strongest_grounding_review() {
    let right = assess("What is 17 * 23?", "What is 17 * 23?", "It is 391.", &[]);
    assert_eq!((right.standing, right.exact.as_deref(), right.corrected), (Standing::Exact, Some("391"), false));
    assert!(assess("What is 17 * 23?", "", "It is 390.", &[]).corrected);
    assert_eq!(assess("What is 1 / 0?", "", "Infinity", &[]).standing, Standing::Unverified);
    let supported = statement("s", ReviewStatus::Supported, "Ada Lovelace", "birth_place", "London");
    let disputed = statement("d", ReviewStatus::Disputed, "Ada Lovelace", "birth_place", "London");
    let uncertain = statement("u", ReviewStatus::Uncertain, "Ada Lovelace", "birth_place", "Marylebone");
    let q = "Where was Ada Lovelace born?";
    let both = assess(q, q, "London.", &[&disputed, &supported, &uncertain]);
    assert_eq!((both.standing, both.sources), (Standing::Supported, vec![disputed.manifest, supported.manifest]));
    assert_eq!(assess(q, q, "Marylebone, London.", &[&uncertain]).standing, Standing::Uncertain);
    assert_eq!(assess(q, q, "Paris.", &[&supported]).standing, Standing::Unverified);
}

#[test]
fn earlier_exchanges_are_read_from_verified_records_and_ranked() {
    let header = RecordHeader::new(Digest::of(b"checkpoint"), Digest::of(b"tokenizer"), 0, 1_000, 256,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 1 }, Limits { max_new: 8, max_seconds: 1.0 }).unwrap();
    let user = |text: &str, at| RecordTurn::User { text: text.into(), recorded_unix_ms: Some(at) };
    let reply = |text: &str, at| RecordTurn::Assistant { text: text.into(), recorded_unix_ms: Some(at), tokens: 2, stop: Stop::EndOfTurn, seconds: 0.1 };
    let mut bytes = serde_json::to_vec(&header).unwrap();
    for turn in [user("my cat is called Miso", 1_001), reply("Miso is a lovely name", 1_002), user("I water the garden on Sundays", 1_003),
        reply("Sundays suit the garden", 1_004), user("unanswered", 1_005)] {
        bytes.push(b'\n');
        bytes.extend(serde_json::to_vec(&turn).unwrap());
    }
    bytes.push(b'\n');
    let episode = Digest::of(b"episode");
    let found = exchanges(episode, Digest::of(&bytes), bytes.as_slice(), 4096).unwrap();
    assert_eq!(found.iter().map(|e| (e.turn, e.user.as_str(), e.assistant.as_str())).collect::<Vec<_>>(),
        [(0, "my cat is called Miso", "Miso is a lovely name"), (1, "I water the garden on Sundays", "Sundays suit the garden")]);
    assert!(exchanges(episode, Digest::of(b"another record"), bytes.as_slice(), 4096).is_err());
    let mut index = ExchangeIndex::default();
    for e in found {
        index.insert(e);
    }
    let best = index.search("what is my cat called?", 1);
    assert_eq!((best[0].0.episode, best[0].0.turn), (episode, 0));
    assert_eq!(index.search("when do I water the garden", 2)[0].0.turn, 1);
}
