// SPDX-License-Identifier: Apache-2.0
//! The draws of A1, from a pool stream and staged tree files the researcher
//! passes on standard input. A unit's draw value is the first eight bytes,
//! little-endian, of SHA-256 of the seed followed by its key. The reference
//! sample and the exam documents are disjoint ranges of that value modulo a
//! million; exam roles follow the value's order.

use std::collections::BTreeMap;
use std::io::{BufRead, Read};

use flate2::read::MultiGzDecoder;
use noetaryn_admission::{sentences, Result};
use noetaryn_store::Digest;
use noetaryn_text::{Document, PoolReader};
use serde_json::Value;

const REFERENCE: u64 = 4_000;
const EXAM: u64 = 7_000;
pub(super) const NATURAL: usize = 2_000;
pub(super) const PER_CLASS: usize = 500;

pub(super) fn draw(seed: u64, key: &str) -> u64 {
    let d = Digest::of(&[&seed.to_le_bytes()[..], key.as_bytes()].concat());
    u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// Documents with their draw values, in draw order.
pub(super) type Drawn = Vec<(u64, Document)>;

/// The reference sample and the exam documents of the training pool
/// `pool`, read as a pool stream.
pub(super) fn pool(input: impl BufRead, pool: &Digest, seed: u64) -> Result<(Drawn, Drawn)> {
    let reader = PoolReader::open(input)?;
    if reader.root != *pool {
        return Err(format!("standard input carries pool {}, not {pool}", reader.root).into());
    }
    let (mut reference, mut exam) = (Vec::new(), Vec::new());
    reader.shards(|shard| {
        for document in shard {
            let value = draw(seed, &document.id());
            if value % 1_000_000 < EXAM {
                document.verify()?;
                if value % 1_000_000 < REFERENCE { &mut reference } else { &mut exam }.push((value, document));
            }
        }
        Ok(())
    })?;
    for list in [&mut reference, &mut exam] {
        list.sort_by_cached_key(|(value, d)| (*value, d.id()));
    }
    Ok((reference, exam))
}

/// The exam roles, in draw order.
#[derive(Debug, Default)]
pub(super) struct Roles {
    pub natural: Vec<Document>,
    pub sources: Vec<Document>,
    pub conflict: Vec<Document>,
    pub abridged: Vec<Document>,
}

fn digit_sentences(text: &str) -> (usize, usize) {
    let held: Vec<_> = sentences(text).into_iter().filter(|s| s.text.bytes().any(|b| b.is_ascii_digit())).collect();
    (held.len(), held.iter().map(|s| s.text.split_whitespace().count()).sum())
}

pub(super) fn roles(exam: Drawn) -> Result<Roles> {
    let mut roles = Roles::default();
    for (_, document) in exam {
        let text = document.body.text().into_owned();
        let (held, words) = digit_sentences(&text);
        if roles.natural.len() < NATURAL {
            roles.natural.push(document);
        } else if roles.sources.len() < 4 * PER_CLASS {
            roles.sources.push(document);
        } else if roles.conflict.len() < PER_CLASS && held >= 3 && words >= 32 {
            roles.conflict.push(document);
        } else if roles.abridged.len() < PER_CLASS && sentences(&text).len() >= 8 {
            roles.abridged.push(document);
        }
    }
    if roles.conflict.len() < PER_CLASS || roles.abridged.len() < PER_CLASS {
        return Err("the exam range holds too few documents for every role".into());
    }
    Ok(roles)
}

fn walk(message: &Value, found: &mut BTreeMap<String, String>) {
    let (Some(id), Some(lang), Some(text)) = (message["message_id"].as_str(), message["lang"].as_str(), message["text"].as_str()) else {
        return;
    };
    if lang != "en" && text.len() >= 200 {
        found.entry(id.to_owned()).or_insert_with(|| text.to_owned());
    }
    message["replies"].as_array().into_iter().flatten().for_each(|reply| walk(reply, found));
}

/// The non-English messages with at least 200 bytes of text of one staged
/// OpenAssistant tree file (gzip JSON lines), by message id.
pub fn messages(tree: &[u8]) -> Result<BTreeMap<String, String>> {
    let mut found = BTreeMap::new();
    let mut text = String::new();
    MultiGzDecoder::new(tree).read_to_string(&mut text)?;
    for line in text.lines() {
        walk(&serde_json::from_str::<Value>(line)?["prompt"], &mut found);
    }
    Ok(found)
}

/// The messages with the smallest draw values.
pub(super) fn foreign(found: BTreeMap<String, String>, seed: u64) -> Result<Vec<(String, String)>> {
    let mut drawn: Vec<_> = found.into_iter().collect();
    drawn.sort_by_cached_key(|(id, _)| (draw(seed, id), id.clone()));
    if drawn.len() < PER_CLASS {
        return Err("the staged trees hold too few non-English messages".into());
    }
    drawn.truncate(PER_CLASS);
    Ok(drawn)
}
