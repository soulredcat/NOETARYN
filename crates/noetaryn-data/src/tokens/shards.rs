// SPDX-License-Identifier: Apache-2.0
//! Token shards of a training pool: one u16 token shard per document shard,
//! bound to the tokenizer's identity. Every document is decoded again and
//! compared with its text before it is written, so a shard holds only
//! lossless encodings.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::formats::tokenshard::TokenShardWriter;
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_text::Body;
use noetaryn_tokenizer::bpe::{Bpe, Role};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::catalog::{derive, require_admitted};
use super::pool;
use crate::source::Result;

const TRANSFORM: &str = "noetaryn.b1.tokens/1";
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

fn encode(cas: &LocalCas, bpe: &Bpe, identity: Digest, shard: &ObjectRef) -> Result<(ObjectRef, u64, u64)> {
    let mut enc = bpe.encoder();
    let mut writer = TokenShardWriter::new(Vec::new(), identity, bpe.vocab_size())?;
    let (mut documents, mut tokens) = (0, 0);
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
        writer.push_document(&ids)?;
        documents += 1;
        tokens += ids.len() as u64;
    }
    let receipt = cas.put_bytes(&writer.finish()?)?;
    Ok((ObjectRef { role: shard.role.clone(), sha256: receipt.digest, bytes: receipt.bytes }, documents, tokens))
}

/// Encodes every document of the pool and publishes a segmented token
/// manifest whose parents are the pool and the tokenizer manifest.
pub async fn tokenize(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, tokenizer: Digest, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    let store = cas.clone();
    require_admitted(db, &[pool, tokenizer]).await?;
    let (bpe, shards) = tokio::task::spawn_blocking(move || -> Result<_> {
        let bpe = load(&store, &tokenizer, &pool)?;
        Ok((bpe, pool::shards(&store, &pool, "train")?))
    })
    .await??;
    let (store, identity) = (cas.clone(), bpe.digest());
    let encoded = tokio::task::spawn_blocking(move || -> Result<Vec<(ObjectRef, u64, u64)>> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        eprintln!("tokenize: encoding {} document shards", shards.len());
        let completed = AtomicUsize::new(0);
        workers.install(|| shards.par_iter().map(|s| {
            let encoded = encode(&store, &bpe, identity, s)?;
            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(100) || done == shards.len() {
                eprintln!("tokenize: encoded {done} of {} shards", shards.len());
            }
            Ok(encoded)
        }).collect())
    })
    .await??;
    let (documents, tokens) = encoded.iter().fold((0, 0), |(d, t), e| (d + e.1, t + e.2));
    let attributes = BTreeMap::from([
        ("format".to_string(), TRANSFORM.to_string()),
        ("tokenizer".into(), identity.to_hex()),
        ("documents".into(), documents.to_string()),
        ("tokens".into(), tokens.to_string()),
    ]);
    let mut tree = SegmentedBuilder::new(ManifestKind::Tokens, vec![pool, tokenizer], attributes)?;
    let mut put = |doc: EncodedManifest| -> Result<()> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for (r, _, _) in &encoded {
        tree.push(r.clone(), &mut put)?;
    }
    let root = cas.put_bytes(&tree.finish(&mut put)?.bytes)?.digest;
    let objects: Vec<Digest> = encoded.iter().map(|e| e.0.sha256).collect();
    derive(db, &cas, &objects, pool, TRANSFORM).await?;
    require_admitted(db, &[pool, tokenizer]).await?;
    eprintln!("tokenize: publishing verified token manifest");
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": root, "tokenizer": identity, "shards": encoded.len(), "documents": documents, "tokens": tokens,
        "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
