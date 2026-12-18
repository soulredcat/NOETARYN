// SPDX-License-Identifier: Apache-2.0
//! Generated checks of quality and dialogue boundaries.

use noetaryn_text::Body;
use serde_json::json;

use crate::dialogue;
use crate::quality::Item;
use crate::source::Kind;

#[test]
fn policy_rejects_short_boilerplate_and_non_english() {
    for (s, why) in [
        ("The word", "short"),
        ("Научное описание воды и озера", "characters"),
        ("Un chat noir dort dans une maison avec son ami. ", "language"),
        ("This article may refer to: the history of the sea. ", "boilerplate"),
    ] {
        let item = Item::prepare("id".into(), Body::Article { text: s.repeat(5) });
        assert_eq!(item.outcome.err(), Some(why));
    }
}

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
