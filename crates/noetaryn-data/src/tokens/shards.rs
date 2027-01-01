// SPDX-License-Identifier: Apache-2.0
//! Token shards of a training pool, bound to the tokenizer's identity and
//! placed in a knowledge tree (place.rs): every document is placed at its
//! path, with its subject and quality tier, automatically, and every shard
//! holds documents of one path. Every document is decoded again and
//! compared with its text before it is written, so a shard holds only
//! lossless encodings.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::formats::tree::{store_chunks, Facet, Tree, TREE_FORMAT};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_text::Body;
use noetaryn_tokenizer::bpe::{Bpe, Role};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::catalog::{derive, require_admitted};
use super::place::{Lineage, Placer, Shelves, BUFFER_BYTES, SHARD_TOKENS};
use super::pool;
use crate::reference::load_engine;
use crate::subjects::load_placement;
use crate::source::Result;

const TRANSFORM: &str = "noetaryn.b1.tokens/2";
const MAX_TOKENIZER_PART: u64 = 1 << 20;

fn load(cas: &LocalCas, tokenizer: &Digest, pool: &Digest) -> Result<Bpe> {
    let m = pool::manifest(cas, tokenizer)?;
    let part = |role: &str| m.object_references.iter().find(|r| r.role == role).ok_or(format!("tokenizer manifest without {role}"));
    let parts = [part("spec")?, part("merges")?];
    let read = |r: &ObjectRef| cas.read_small(&r.sha256, MAX_TOKENIZER_PART);
    let bpe = Bpe::load(&read(parts[0])?, &read(parts[1])?)?;
    let lineage = match m.parent_digests.as_slice() {
        [fitted] => fitted == pool || same_holdout(cas, fitted, pool)?,
        _ => false,
    };
    if m.kind != ManifestKind::Tokenizer || m.attributes.get("tokenizer") != Some(&bpe.digest().to_hex()) || !lineage {
        return Err(format!("{tokenizer} is not a tokenizer fitted on training pool {pool} or on one with its hold-out").into());
    }
    Ok(bpe)
}

/// Whether two training pools exclude the same evaluator hold-out, so that a
/// model family's tokenizer, fitted on one, never saw what the other holds
/// out and may encode it.
fn same_holdout(cas: &LocalCas, a: &Digest, b: &Digest) -> Result<bool> {
    let held = |d: &Digest| -> Result<Option<String>> {
        let m = pool::manifest(cas, d)?;
        let train = m.kind == ManifestKind::Dataset && m.attributes.get("split").map(String::as_str) == Some("train");
        Ok(m.attributes.get("held_out_identities_sha256").filter(|_| train).cloned())
    };
    Ok(matches!((held(a)?, held(b)?), (Some(x), Some(y)) if x == y))
}

/// The documents of one pool shard, each with its path and its tokens,
/// in pool order. Every document is decoded again and compared with its text.
fn encode(cas: &LocalCas, bpe: &Bpe, placer: &Placer, shard: &ObjectRef) -> Result<Vec<(Vec<Facet>, Vec<u32>)>> {
    let mut enc = bpe.encoder();
    let mut out = Vec::new();
    for record in pool::records(cas, shard)? {
        let ids = match &record.body {
            Body::Article { text } => enc.document(text),
            Body::Dialogue { turns } => {
                let turns: Vec<(Role, &str)> = turns.iter().map(|t| Ok((Role::parse(&t.role)?, t.text.as_str()))).collect::<Result<_>>()?;
                enc.dialogue(turns)
            }
        };
        if bpe.decode(&ids)? != record.body.texts().concat().as_bytes() {
            return Err(format!("document {} does not decode to its text", record.key).into());
        }
        out.push((placer.place(&record)?, ids));
    }
    Ok(out)
}

/// Encodes the pool's shards `jobs` at a time and shelves their documents
/// in pool order, so the shards and the tree depend only on the pool.
fn shelve(cas: &LocalCas, bpe: &Bpe, placer: &Placer, shards: &[ObjectRef], jobs: usize) -> Result<(Tree, Vec<ObjectRef>)> {
    let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let mut shelves = Shelves::new(cas, bpe.digest(), bpe.vocab_size(), SHARD_TOKENS, BUFFER_BYTES);
    eprintln!("tokenize: encoding {} document shards", shards.len());
    for (index, batch) in shards.chunks(jobs).enumerate() {
        let encoded: Vec<_> = workers.install(|| batch.par_iter().map(|s| encode(cas, bpe, placer, s)).collect::<Result<_>>())?;
        for (path, ids) in encoded.into_iter().flatten() {
            shelves.push(path, &ids)?;
        }
        let (before, done) = (index * jobs, index * jobs + batch.len());
        if done / 100 != before / 100 || done == shards.len() {
            eprintln!("tokenize: encoded {done} of {} shards", shards.len());
        }
    }
    shelves.finish()
}

/// Encodes every document of the pool, places it in the knowledge tree and
/// publishes a segmented token manifest whose parents are the pool, the
/// tokenizer manifest and the placement manifest, when one places subjects.
/// Its leaves are the tree's node chunks, then the token shards in tree
/// order.
pub async fn tokenize(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, tokenizer: Digest, placement: Option<Digest>, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    let store = cas.clone();
    let inputs: Vec<Digest> = [pool, tokenizer].into_iter().chain(placement).collect();
    require_admitted(db, &inputs).await?;
    let lineage = Lineage::of(&cas, &pool)?;
    let (engine, _) = load_engine(db, &cas, &lineage.reference).await?;
    let (identity, tree, shards, chunks) = tokio::task::spawn_blocking(move || -> Result<_> {
        let bpe = load(&store, &tokenizer, &pool)?;
        let subjects = placement.map(|p| load_placement(&store, &p)).transpose()?;
        let placer = Placer::new(lineage, engine, subjects);
        let (tree, shards) = shelve(&store, &bpe, &placer, &pool::shards(&store, &pool, "train")?, jobs)?;
        let chunks = store_chunks(store.as_ref(), &tree)?;
        Ok((bpe.digest(), tree, shards, chunks))
    })
    .await??;
    let total = tree.root().total;
    let mut attributes = BTreeMap::from([
        ("format".to_string(), TRANSFORM.to_string()),
        ("tokenizer".into(), identity.to_hex()),
        ("documents".into(), total.documents.to_string()),
        ("tokens".into(), total.tokens.to_string()),
        ("tree.format".into(), TREE_FORMAT.into()),
        ("tree.nodes".into(), tree.nodes().len().to_string()),
        ("tree.depth".into(), tree.depth().to_string()),
    ]);
    if let Some(p) = placement {
        attributes.insert("placement".into(), p.to_hex());
    }
    let mut builder = SegmentedBuilder::new(ManifestKind::Tokens, inputs.clone(), attributes)?;
    let mut put = |doc: EncodedManifest| -> Result<()> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for r in chunks.iter().chain(&shards) {
        builder.push(r.clone(), &mut put)?;
    }
    let root = cas.put_bytes(&builder.finish(&mut put)?.bytes)?.digest;
    let objects: Vec<Digest> = chunks.iter().chain(&shards).map(|r| r.sha256).collect();
    derive(db, &cas, &objects, pool, TRANSFORM).await?;
    require_admitted(db, &inputs).await?;
    eprintln!("tokenize: publishing verified token manifest");
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    let branches: Vec<Value> = tree.nodes().iter().filter(|n| (1..=2).contains(&n.path.len())).map(|n| json!({
        "path": n.path.iter().map(ToString::to_string).collect::<Vec<_>>(), "shards": n.total.shards,
        "documents": n.total.documents, "tokens": n.total.tokens,
    })).collect();
    Ok(json!({
        "manifest": root, "tokenizer": identity, "shards": shards.len(), "documents": total.documents, "tokens": total.tokens,
        "tree": {"nodes": tree.nodes().len(), "depth": tree.depth(), "chunks": chunks.len(), "branches": branches}, "placement": placement,
        "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
