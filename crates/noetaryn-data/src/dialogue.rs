// SPDX-License-Identifier: Apache-2.0
//! Stream human dialogue. Invalid turns prune their descendants. Branches
//! become separate conversations identified by their final message.

use std::io::{BufReader, Read};

use flate2::read::MultiGzDecoder;
use noetaryn_text::{Body, Turn};
use rayon::prelude::*;
use serde::Deserialize;

use crate::item::Item;
use crate::source::{line, Kind, Result};

const LIMIT: usize = 4 << 20;

#[derive(Deserialize)]
struct Tree {
    prompt: Message,
}

#[derive(Deserialize)]
struct Message {
    message_id: String,
    text: Option<String>,
    role: String,
    lang: String,
    synthetic: Option<bool>,
    deleted: Option<bool>,
    review_result: Option<bool>,
    #[serde(default)]
    replies: Vec<Message>,
}

fn walk<'a>(msg: &'a Message, path: &mut Vec<&'a Message>, items: &mut Vec<Item>, left: &mut usize) -> Result<()> {
    let key = msg.message_id.clone();
    let role = if path.len().is_multiple_of(2) {
        "prompter"
    } else {
        "assistant"
    };
    let approved = msg.lang == "en"
        && msg.synthetic == Some(false)
        && msg.deleted == Some(false)
        && msg.review_result == Some(true)
        && msg.role == role
        && !key.trim().is_empty()
        && msg.text.as_deref().is_some_and(|s| !s.trim().is_empty());
    if !approved {
        items.push(Item::reject(key, "message_policy"));
        return Ok(());
    }
    path.push(msg);
    let before = items.len();
    for child in &msg.replies {
        walk(child, path, items, left)?;
    }
    if items[before..].iter().all(|item| item.outcome.is_err()) {
        if role == "assistant" {
            let size = path.iter().map(|m| m.text.as_ref().unwrap().len()).sum();
            *left = left.checked_sub(size).ok_or("expanded dialogue exceeds tree budget")?;
            let turns = path
                .iter()
                .map(|m| Turn {
                    role: if m.role == "prompter" { "user" } else { "assistant" }.into(),
                    text: m.text.as_ref().unwrap().trim().to_owned(),
                })
                .collect();
            items.push(Item::new(key, Body::Dialogue { turns }));
        } else if msg.replies.is_empty() {
            items.push(Item::reject(key, "incomplete"));
        }
    }
    path.pop();
    Ok(())
}

#[derive(Deserialize)]
struct Dolly {
    instruction: String,
    context: String,
    response: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generated {
    id: String,
    turns: Vec<Turn>,
}

/// A generated conversation: user and assistant turns alternate from the
/// user's, end with the assistant's and are nonempty.
fn generated(s: &str) -> Result<Item> {
    let g: Generated = serde_json::from_str(s)?;
    let roles_alternate = g.turns.iter().enumerate().all(|(i, t)| t.role == ["user", "assistant"][i % 2] && !t.text.trim().is_empty());
    if g.id.trim().is_empty() || g.turns.len() < 2 || !g.turns.len().is_multiple_of(2) || !roles_alternate {
        return Ok(Item::reject(g.id, "incomplete"));
    }
    Ok(Item::new(g.id, Body::Dialogue { turns: g.turns }))
}

pub(crate) fn parse(kind: Kind, row: usize, s: &str) -> Result<Vec<Item>> {
    if kind == Kind::Generated {
        return Ok(vec![generated(s)?]);
    }
    if kind == Kind::Dolly {
        let d: Dolly = serde_json::from_str(s)?;
        let key = row.to_string();
        let mut text = d.instruction.trim().to_owned();
        if text.is_empty() || d.response.trim().is_empty() {
            return Ok(vec![Item::reject(key, "incomplete")]);
        }
        if !d.context.trim().is_empty() {
            text.push_str("\n\n");
            text.push_str(d.context.trim());
        }
        let turns = vec![
            Turn { role: "user".into(), text },
            Turn {
                role: "assistant".into(),
                text: d.response.trim().to_owned(),
            },
        ];
        return Ok(vec![Item::new(key, Body::Dialogue { turns })]);
    }
    let tree: Tree = serde_json::from_str(s)?;
    let mut items = vec![];
    let mut left = LIMIT.min(s.len() * 8);
    walk(&tree.prompt, &mut vec![], &mut items, &mut left)?;
    Ok(items)
}

pub(crate) fn read(
    kind: Kind,
    input: Box<dyn Read + Send>,
    budget: &mut u64,
    mut push: impl FnMut(Item) -> Result<()>,
) -> Result<()> {
    let reader: Box<dyn Read> = match kind {
        Kind::Dolly | Kind::Generated => input,
        _ => Box::new(MultiGzDecoder::new(input)),
    };
    let mut reader = BufReader::with_capacity(128 << 10, reader);
    let mut row = 0;
    loop {
        let mut lines = vec![];
        let mut bytes = 0;
        while lines.len() < 1024 && bytes < LIMIT {
            let Some(s) = line(&mut reader, LIMIT, budget)? else {
                break;
            };
            row += 1;
            bytes += s.len();
            lines.push((row, s));
        }
        if lines.is_empty() {
            return Ok(());
        }
        let batch: Vec<_> = lines.par_iter().map(|(n, s)| parse(kind, *n, s)).collect();
        for result in batch {
            for item in result? {
                push(item)?;
            }
        }
    }
}
