// SPDX-License-Identifier: Apache-2.0
//! Generated checks of dialogue boundaries and reader limits.

use serde_json::json;

use crate::dialogue;
use crate::source::Kind;

#[test]
fn trees_prune_bad_turns_without_joining_siblings() {
    let answer = json!({"message_id":"yes", "role":"assistant", "lang":"en", "synthetic":false,
        "deleted":false, "review_result":true, "text":"The light is scattered by the air."});
    let mut rejected = vec![];
    for (field, value) in [
        ("lang", json!("fr")),
        ("synthetic", json!(true)),
        ("synthetic", json!(null)),
        ("review_result", json!(false)),
        ("deleted", json!(true)),
        ("role", json!("prompter")),
    ] {
        let mut a = answer.clone();
        a[field] = value;
        a["replies"] = json!([{"message_id":"child", "role":"prompter", "lang":"en"}]);
        rejected.push(a);
    }
    rejected.push(answer);
    let mut tree = json!({"prompt":{"message_id":"root","lang":"en","role":"prompter",
        "synthetic":false,"deleted":false,"review_result":true,"text":"Why is the sky blue?",
        "replies":rejected}});
    let items = dialogue::parse(Kind::Oasst1, 1, &tree.to_string()).unwrap();
    assert_eq!(items.len(), 7);
    assert_eq!(items.iter().filter(|r| r.outcome.is_ok()).count(), 1);
    tree["prompt"]["synthetic"] = json!(true);
    let items = dialogue::parse(Kind::Oasst2, 1, &tree.to_string()).unwrap();
    assert_eq!(items.len(), 1);
    assert!(items[0].outcome.is_err());
}

#[test]
fn dialogue_readers_refuse_partial_and_oversize_input() {
    for (kind, bytes) in [(Kind::Dolly, b"{bad".to_vec()), (Kind::Oasst2, vec![31, 139, 8])] {
        let input = Box::new(std::io::Cursor::new(bytes));
        let mut budget = 1000;
        assert!(dialogue::read(kind, input, &mut budget, |_| Ok(())).is_err());
    }
    let input = Box::new(std::io::Cursor::new(vec![b'x'; 100]));
    let mut budget = 10;
    assert!(dialogue::read(Kind::Dolly, input, &mut budget, |_| Ok(())).is_err());
}

#[test]
fn generated_conversations_alternate_from_the_user_to_the_assistant() {
    let line = |turns: serde_json::Value| json!({"id": "g1", "turns": turns}).to_string();
    let good = line(json!([{"role": "user", "text": "Where was Ada born?"}, {"role": "assistant", "text": "In Velm."}]));
    let items = dialogue::parse(Kind::Generated, 1, &good).unwrap();
    assert!(matches!(&items[..], [item] if item.key == "g1" && item.outcome.is_ok()));
    for bad in [
        json!([{"role": "assistant", "text": "In Velm."}, {"role": "user", "text": "Where?"}]),
        json!([{"role": "user", "text": "Where was Ada born?"}]),
        json!([{"role": "user", "text": "Where?"}, {"role": "assistant", "text": " "}]),
    ] {
        let items = dialogue::parse(Kind::Generated, 1, &line(bad)).unwrap();
        assert!(matches!(&items[..], [item] if matches!(item.outcome, Err("incomplete"))));
    }
    assert!(dialogue::parse(Kind::Generated, 1, r#"{"id": "g1", "turns": [], "extra": 1}"#).is_err());
}
