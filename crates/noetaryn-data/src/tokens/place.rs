// SPDX-License-Identifier: Apache-2.0
//! Automatic placement of every document into the knowledge tree
//! (`noetaryn_store::formats::tree`), from what the pipeline already knows
//! of it: its form (article or dialogue), its subject when a certified
//! placement is given (`noetaryn_place`), its quality tier, then the kind of
//! its source, then the source itself. Nobody assigns a document to a branch
//! by hand. The source is found in the pool's own lineage, so a document
//! whose source is not one of its pool's reviewed raw manifests is refused.
//! The tier is measured again under the admission policy and reference that
//! admitted the pool, the one reference in its lineage, so it is the tier
//! the decision ledger recorded for the document.
//!
//! Documents of one path are written into token shards of at most
//! [`SHARD_TOKENS`] tokens, in pool order. Open shards are bounded
//! together by [`BUFFER_BYTES`]: past it, the largest is written early, so a
//! tree of any breadth is built in bounded memory and the same pool always
//! gives the same shards.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use noetaryn_admission::{Engine, Kind};
use noetaryn_place::Placement;
use noetaryn_store::formats::tokenshard::{TokenDtype, TokenShardWriter};
use noetaryn_store::formats::tree::{Facet, TreeBuilder};
use noetaryn_store::{Digest, LocalCas, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::Document;

use super::pool;
use crate::reference::FORMAT as REFERENCE_FORMAT;
use crate::source::Result;

/// Tokens of a full token shard (8 MiB of u16 tokens).
pub(super) const SHARD_TOKENS: u64 = 1 << 22;
/// Bytes that open shards of all paths may hold together.
pub(super) const BUFFER_BYTES: u64 = 512 << 20;
const RAW_FORMAT: &str = "noetaryn.b1.raw/1";
/// Pool formats whose parents lead to the raw manifests of their sources.
const POOL_FORMATS: [&str; 2] = ["noetaryn.b1.pool/1", "noetaryn.b1.split/1"];

/// What the lineage of a pool says about its documents.
pub(super) struct Lineage {
    /// Raw file digest: its raw manifest and the source's kind.
    origins: HashMap<Digest, (Digest, String)>,
    /// The admission reference manifest that admitted the pool.
    pub reference: Digest,
}

impl Lineage {
    /// Finds every raw manifest and the admission reference in the lineage
    /// of `pool`, through pools only.
    pub fn of(cas: &LocalCas, pool: &Digest) -> Result<Self> {
        let (mut origins, mut references, mut seen, mut queue) = (HashMap::new(), BTreeSet::new(), BTreeSet::new(), vec![*pool]);
        while let Some(d) = queue.pop() {
            if !seen.insert(d) {
                continue;
            }
            let m = pool::manifest(cas, &d)?;
            let format = m.attributes.get("format").map(String::as_str);
            if m.kind != ManifestKind::Dataset {
                continue;
            }
            if format == Some(REFERENCE_FORMAT) {
                references.insert(d);
            } else if format == Some(RAW_FORMAT) {
                let raw = m.object_references.iter().find(|r| r.role == "raw").ok_or(format!("raw manifest {d} without its raw file"))?;
                let kind = m.attributes.get("kind").ok_or(format!("raw manifest {d} without its kind"))?;
                origins.insert(raw.sha256, (d, kind.clone()));
            } else if format.is_some_and(|f| POOL_FORMATS.contains(&f)) {
                queue.extend(m.parent_digests.iter().copied());
            }
        }
        if origins.is_empty() {
            return Err(format!("the lineage of pool {pool} names no raw source").into());
        }
        let mut references = references.into_iter();
        match (references.next(), references.next()) {
            (Some(reference), None) => Ok(Self { origins, reference }),
            _ => Err(format!("the lineage of pool {pool} must name exactly one admission reference").into()),
        }
    }
}

/// Places a pool's documents: its lineage, the engine of its reference and,
/// when one is given, a certified subject placement.
pub(super) struct Placer {
    lineage: Lineage,
    engine: Engine,
    subjects: Option<Placement>,
}

impl Placer {
    pub fn new(lineage: Lineage, engine: Engine, subjects: Option<Placement>) -> Self {
        Self { lineage, engine, subjects }
    }

    /// The path of `doc`: `form`, one `subject` facet per level of its
    /// placement (or `subject=unplaced`) when there is a placement, then
    /// `tier`, `kind` and `source`.
    pub fn place(&self, doc: &Document) -> Result<Vec<Facet>> {
        let (raw, kind) = self.lineage.origins.get(&doc.source_sha256).ok_or_else(|| format!("document {} comes from no source of its pool", doc.key))?;
        let (form, unit) = if doc.body.is_dialogue() { ("dialogue", Kind::Dialogue) } else { ("article", Kind::Article) };
        let text = doc.body.text();
        let mut path = vec![Facet::new("form", form)?];
        if let Some(p) = &self.subjects {
            for subject in p.place(kind, &text)? {
                path.push(Facet::new("subject", subject)?);
            }
        }
        let tier = self.engine.tier(unit, &self.engine.measure(&text))?;
        path.extend([Facet::new("tier", tier)?, Facet::new("kind", kind)?, Facet::new("source", &raw.to_hex())?]);
        Ok(path)
    }
}

/// The leaf role of a shard of `path`: its form, as pools name shards.
fn role(path: &[Facet]) -> &'static str {
    match path.iter().find(|f| f.name() == "form").map(Facet::value) {
        Some("dialogue") => "dialogues",
        _ => "articles",
    }
}

/// An open token shard of one path.
struct Open {
    writer: TokenShardWriter<Vec<u8>>,
    documents: u64,
    tokens: u64,
}

/// Token shards of every path, written as they fill and placed in the tree.
pub(super) struct Shelves<'a> {
    cas: &'a LocalCas,
    tokenizer: Digest,
    vocab: u32,
    /// Bytes of one stored token.
    width: u64,
    /// A shard is written once it holds this many tokens.
    shard_tokens: u64,
    /// Bytes all open shards may hold together.
    buffer_bytes: u64,
    open: BTreeMap<Vec<Facet>, Open>,
    buffered: u64,
    tree: TreeBuilder,
}

impl<'a> Shelves<'a> {
    /// Shelves of shards of `shard_tokens` tokens that hold at most
    /// `buffer_bytes` together while open.
    pub fn new(cas: &'a LocalCas, tokenizer: Digest, vocab: u32, shard_tokens: u64, buffer_bytes: u64) -> Self {
        let width = if TokenDtype::for_vocab(vocab) == TokenDtype::U16 { 2 } else { 4 };
        Self { cas, tokenizer, vocab, width, shard_tokens, buffer_bytes, open: BTreeMap::new(), buffered: 0, tree: TreeBuilder::new() }
    }

    /// Appends one document's tokens to the shard of its path.
    pub fn push(&mut self, path: Vec<Facet>, ids: &[u32]) -> Result<()> {
        if !self.open.contains_key(&path) {
            let writer = TokenShardWriter::new(Vec::new(), self.tokenizer, self.vocab)?;
            self.open.insert(path.clone(), Open { writer, documents: 0, tokens: 0 });
        }
        let open = self.open.get_mut(&path).expect("opened above");
        open.writer.push_document(ids)?;
        open.documents += 1;
        open.tokens += ids.len() as u64;
        self.buffered += self.width * ids.len() as u64;
        if open.tokens >= self.shard_tokens {
            self.write(&path)?;
        }
        while self.buffered > self.buffer_bytes {
            let largest = self.open.iter().max_by_key(|(p, o)| (o.tokens, std::cmp::Reverse((*p).clone()))).map(|(p, _)| p.clone());
            self.write(&largest.expect("buffered bytes belong to an open shard"))?;
        }
        Ok(())
    }

    fn write(&mut self, path: &[Facet]) -> Result<()> {
        let open = self.open.remove(path).expect("an open shard");
        self.buffered -= self.width * open.tokens;
        let receipt = self.cas.put_bytes(&open.writer.finish()?)?;
        let shard = ObjectRef { role: role(path).into(), sha256: receipt.digest, bytes: receipt.bytes };
        self.tree.place(path.to_vec(), shard, open.documents, open.tokens)?;
        Ok(())
    }

    /// Writes every open shard and returns the tree and its shards in tree order.
    pub fn finish(mut self) -> Result<(noetaryn_store::formats::tree::Tree, Vec<ObjectRef>)> {
        let paths: Vec<Vec<Facet>> = self.open.keys().cloned().collect();
        for p in paths {
            self.write(&p)?;
        }
        Ok(self.tree.finish()?)
    }
}
