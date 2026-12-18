// SPDX-License-Identifier: Apache-2.0
//! Reading a token manifest from the CAS: tokenizer, shards, validation split.

use std::io;

use noetaryn_store::formats::tokenshard::{TokenDtype, TokenShard, HEADER_BYTES};
use noetaryn_store::manifest::{walk_leaves, MAX_MANIFEST_BYTES};
use noetaryn_store::{Digest, LocalCas, MappedObject, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_tokenizer::bpe::Bpe;

use crate::compute::cpu::parallel::par_map;
use crate::evaluation::scoring::TokenDocs;
use crate::training::{DocumentSpan, TokenBytes, TokenStream};

use super::assistant_ranges;

/// Format of the token manifests this reader accepts.
pub const TOKENS_FORMAT: &str = "noetaryn.b1.tokens/1";
/// Largest stored tokenizer part (specification or merge table).
const MAX_TOKENIZER_PART: u64 = 1 << 20;

/// The training stream and validation documents of a token manifest.
#[derive(Debug)]
pub struct CorpusTokens {
    pub tokenizer: Bpe,
    pub train: TokenStream,
    pub train_documents: usize,
    pub valid: TokenDocs,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn manifest(cas: &LocalCas, digest: &Digest) -> io::Result<Manifest> {
    Manifest::decode_verified(&cas.read_small(digest, MAX_MANIFEST_BYTES as u64).map_err(io::Error::other)?, digest).map_err(|e| bad(e.to_string()))
}

/// The tokenizer v2 of identity `identity` from `cas`: its specification is
/// the object of that digest, and names the digest of its merge table.
pub fn tokenizer_of(cas: &LocalCas, identity: &Digest) -> io::Result<Bpe> {
    let spec = cas.read_small(identity, MAX_TOKENIZER_PART).map_err(io::Error::other)?;
    let named: serde_json::Value = serde_json::from_slice(&spec).map_err(|e| bad(e.to_string()))?;
    let merges: Digest = named["merges_sha256"].as_str().and_then(|h| h.parse().ok()).ok_or_else(|| bad("specification without merges_sha256"))?;
    let merges = cas.read_small(&merges, MAX_TOKENIZER_PART).map_err(io::Error::other)?;
    Bpe::load(&spec, &merges).map_err(|e| bad(e.to_string()))
}

/// The tokenizer v2 of a tokenizer manifest.
fn tokenizer(cas: &LocalCas, m: &Manifest) -> io::Result<Bpe> {
    let spec = m.object_references.iter().find(|r| r.role == "spec").ok_or_else(|| bad("tokenizer manifest without spec"))?;
    let bpe = tokenizer_of(cas, &spec.sha256)?;
    if m.attributes.get("tokenizer") != Some(&bpe.digest().to_hex()) {
        return Err(bad("tokenizer manifest and its tokenizer disagree"));
    }
    Ok(bpe)
}

/// True when document `index` of `shard` belongs to validation.
pub(super) fn held_out(shard: &Digest, index: u64, per_million: u32) -> bool {
    let d = Digest::of(&[b"noetaryn-valid".as_slice(), shard.as_bytes(), &index.to_le_bytes()].concat());
    u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("eight bytes")) % 1_000_000 < u64::from(per_million)
}

/// Reads the token manifest `tokens` from `cas`: training documents in the
/// order of `seed`, read in place from verified mappings of the shards, and
/// validation documents with their text bytes. Shards are verified and
/// parsed on `threads` threads.
pub fn load(cas: &LocalCas, tokens: &Digest, valid_per_million: u32, seed: u64, threads: usize) -> io::Result<CorpusTokens> {
    load_selected(cas, tokens, valid_per_million, seed, threads, false)
}

/// Reads only dialogue shards for assistant-answer fine-tuning, keeping the
/// same document split as base training and counting only assistant text bytes.
pub fn load_dialogue(cas: &LocalCas, tokens: &Digest, valid_per_million: u32, seed: u64, threads: usize) -> io::Result<CorpusTokens> {
    let corpus = load_selected(cas, tokens, valid_per_million, seed, threads, true)?;
    if corpus.train_documents == 0 || corpus.valid.docs.is_empty() || corpus.valid.bytes == 0 {
        return Err(bad("dialogue tuning needs assistant answers on both sides of the validation split"));
    }
    Ok(corpus)
}

fn load_selected(cas: &LocalCas, tokens: &Digest, valid_per_million: u32, seed: u64, threads: usize, dialogue_only: bool) -> io::Result<CorpusTokens> {
    if valid_per_million > 1_000_000 {
        return Err(bad("valid_per_million must be at most 1000000"));
    }
    let root = manifest(cas, tokens)?;
    if root.kind != ManifestKind::Tokens || root.attributes.get("format").map(String::as_str) != Some(TOKENS_FORMAT) {
        return Err(bad(format!("{tokens} is not a {TOKENS_FORMAT} manifest")));
    }
    let mut parents = Vec::new();
    for p in &root.parent_digests {
        let m = manifest(cas, p)?;
        if m.kind == ManifestKind::Tokenizer {
            parents.push(tokenizer(cas, &m)?);
        }
    }
    let [bpe]: [Bpe; 1] = parents.try_into().map_err(|_| bad("a token manifest names exactly one tokenizer"))?;
    let identity = bpe.digest();
    if root.attributes.get("tokenizer") != Some(&identity.to_hex()) {
        return Err(bad("token manifest and its tokenizer disagree"));
    }
    type Error = Box<dyn std::error::Error + Send + Sync>;
    let mut leaves = Vec::new();
    let mut load = |d: &Digest| -> Result<Manifest, Error> { Ok(manifest(cas, d)?) };
    let mut visit = |r: &ObjectRef| -> Result<(), Error> {
        if !dialogue_only || r.role == "dialogues" {
            leaves.push(r.clone());
        }
        Ok(())
    };
    walk_leaves(&root, &mut load, &mut visit).map_err(|e| bad(e.to_string()))?;
    let read = |leaf: &ObjectRef| -> io::Result<Shard> {
        let bytes = cas.map_verified(&leaf.sha256).map_err(io::Error::other)?;
        let shard = TokenShard::parse(&bytes).map_err(|e| bad(e.to_string()))?;
        if shard.tokenizer != identity || shard.vocab_size != bpe.vocab_size() || shard.dtype != TokenDtype::U16 {
            return Err(bad(format!("token shard {} was written with another tokenizer", leaf.sha256)));
        }
        let (mut spans, mut valid) = (Vec::new(), TokenDocs::default());
        for doc in 0..shard.document_count {
            let is_valid = held_out(&leaf.sha256, doc, valid_per_million);
            if dialogue_only {
                let tokens = shard.document(doc);
                let answers = assistant_ranges(&tokens)?;
                if answers.is_empty() {
                    continue;
                }
                if is_valid {
                    for range in answers {
                        valid.bytes += bpe.decode(&tokens[range]).map_err(|e| bad(e.to_string()))?.len() as u64;
                    }
                    valid.docs.push(tokens);
                    continue;
                }
            } else if is_valid {
                let tokens = shard.document(doc);
                valid.bytes += bpe.decode(&tokens).map_err(|e| bad(e.to_string()))?.len() as u64;
                valid.docs.push(tokens);
                continue;
            }
            let (s, e) = shard.document_range(doc);
            spans.push((HEADER_BYTES + 2 * s, u32::try_from(e - s).map_err(|_| bad("document exceeds u32 tokens"))?));
        }
        Ok(Shard { bytes, spans, valid })
    };
    let (mut segments, mut spans, mut valid) = (Vec::new(), Vec::new(), TokenDocs::default());
    for (i, shard) in par_map(&leaves, threads, || (), |(), leaf| read(leaf)).into_iter().enumerate() {
        let shard = shard?;
        let segment = u32::try_from(i).map_err(|_| bad("too many token shards"))?;
        spans.extend(shard.spans.into_iter().map(|(at, len)| DocumentSpan { segment, len, at }));
        segments.push(TokenBytes::Mapped(shard.bytes));
        valid.docs.extend(shard.valid.docs);
        valid.bytes += shard.valid.bytes;
    }
    let train_documents = spans.len();
    Ok(CorpusTokens { tokenizer: bpe, train: TokenStream::new(segments, spans, seed), train_documents, valid })
}

/// A verified token shard: its training documents as `(byte, tokens)` and
/// its validation documents.
struct Shard {
    bytes: MappedObject,
    spans: Vec<(u64, u32)>,
    valid: TokenDocs,
}
