// SPDX-License-Identifier: Apache-2.0
//! Drawing the hold-out. A document is held out when the SHA-256 of the
//! selection tag, the seed and the document's identity falls below its
//! kind's rate. The choice depends only on the pool and the seed, never on
//! order, and the seed stays in the evaluator's state.

use std::io::{self, BufRead};

use noetaryn_store::{Digest, ManifestKind};
use noetaryn_text::{Document, PoolReader, StreamCounts};
use serde::{Deserialize, Serialize};

use crate::custody::invalid;

const SELECTION: &str = "noetaryn.holdout/1";

/// Documents held out per million, by kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rates {
    pub articles_per_million: u32,
    pub dialogues_per_million: u32,
}

/// What a hold-out drew from its pool.
#[derive(Debug, Clone, Serialize)]
pub struct DrawSummary {
    pub pool_sha256: Digest,
    pub stream: StreamCounts,
    pub rates: Rates,
    pub selection: &'static str,
    pub held_out_articles: u64,
    pub held_out_dialogues: u64,
    pub held_out_text_bytes: u64,
    /// SHA-256 of [`identities`]: what the researcher receives.
    pub identities_sha256: Digest,
}

/// Whether the document `id` is held out under `seed` at `per_million`.
pub fn selected(seed: u64, id: &str, per_million: u32) -> bool {
    let hex = Digest::of(format!("{SELECTION}\n{seed}\n{id}").as_bytes()).to_hex();
    let x = u64::from_str_radix(&hex[..16], 16).expect("a digest is hexadecimal");
    (u128::from(x) * 1_000_000) >> 64 < u128::from(per_million)
}

/// The identities of the held-out documents, sorted, one per line.
pub fn identities(held: &[Document]) -> String {
    let mut ids: Vec<String> = held.iter().map(Document::id).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter().map(|id| id + "\n").collect()
}

/// Requires a UTF-8 JSONL dataset of `split`.
pub(super) fn require_split(reader: &PoolReader<impl BufRead>, split: &str) -> io::Result<()> {
    let m = &reader.manifest;
    let attr = |k: &str| m.attributes.get(k).map(String::as_str);
    if m.kind != ManifestKind::Dataset || attr("encoding") != Some("utf8-jsonl") || attr("split") != Some(split) {
        return Err(invalid(format!("{} is not a UTF-8 JSONL dataset with split {split:?}", reader.root)));
    }
    Ok(())
}

/// Reads an unsplit pool from `input` and returns its held-out documents in
/// pool order.
pub fn draw(input: impl BufRead, seed: u64, rates: Rates) -> io::Result<(Vec<Document>, DrawSummary)> {
    let reader = PoolReader::open(input).map_err(io::Error::other)?;
    require_split(&reader, "unsplit")?;
    let pool_sha256 = reader.root;
    let mut held = Vec::new();
    let stream = reader
        .shards(|shard| {
            for d in shard {
                let rate = if d.body.is_dialogue() { rates.dialogues_per_million } else { rates.articles_per_million };
                if selected(seed, &d.id(), rate) {
                    held.push(d);
                }
            }
            Ok(())
        })
        .map_err(io::Error::other)?;
    if held.is_empty() {
        return Err(invalid("the hold-out selected no document; raise the rates"));
    }
    let dialogues = held.iter().filter(|d| d.body.is_dialogue()).count() as u64;
    let summary = DrawSummary {
        pool_sha256,
        stream,
        rates,
        selection: SELECTION,
        held_out_articles: held.len() as u64 - dialogues,
        held_out_dialogues: dialogues,
        held_out_text_bytes: held.iter().map(|d| d.body.texts().iter().map(|t| t.len() as u64).sum::<u64>()).sum(),
        identities_sha256: Digest::of(identities(&held).as_bytes()),
    };
    Ok((held, summary))
}
