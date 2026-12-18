// SPDX-License-Identifier: Apache-2.0
//! Reading a training pool: a segmented dataset manifest whose leaves are
//! UTF-8 JSONL shards of normalized documents (pipeline.rs), split "train".

use noetaryn_store::manifest::{walk_leaves, MAX_MANIFEST_BYTES};
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use serde::Deserialize;

use crate::pipeline::SHARD;
use crate::source::Result;

#[derive(Deserialize)]
pub(super) struct Record {
    pub key: String,
    pub body: Body,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(super) enum Body {
    Article { text: String },
    Dialogue { turns: Vec<Turn> },
}

#[derive(Deserialize)]
pub(super) struct Turn {
    pub role: String,
    pub text: String,
}

impl Body {
    /// The texts of the document in order: an article, or every turn.
    pub fn texts(&self) -> Vec<&str> {
        match self {
            Self::Article { text } => vec![text],
            Self::Dialogue { turns } => turns.iter().map(|t| t.text.as_str()).collect(),
        }
    }
}

pub(super) fn manifest(cas: &LocalCas, digest: &Digest) -> Result<Manifest> {
    Ok(Manifest::decode_verified(&cas.read_small(digest, MAX_MANIFEST_BYTES as u64)?, digest)?)
}

/// The document shards (articles and dialogues) of a training pool, in order.
pub(super) fn shards(cas: &LocalCas, pool: &Digest) -> Result<Vec<ObjectRef>> {
    let root = manifest(cas, pool)?;
    let attr = |k: &str| root.attributes.get(k).map(String::as_str);
    if root.kind != ManifestKind::Dataset || attr("encoding") != Some("utf8-jsonl") || attr("split") != Some("train") {
        return Err(format!("{pool} is not a training pool (a UTF-8 JSONL dataset with split \"train\")").into());
    }
    let mut out = Vec::new();
    walk_leaves(&root, &mut |d: &Digest| manifest(cas, d), &mut |r: &ObjectRef| {
        if r.role == "articles" || r.role == "dialogues" {
            out.push(r.clone());
        }
        Ok(())
    })?;
    if out.is_empty() {
        return Err("the training pool holds no document shard".into());
    }
    Ok(out)
}

/// The records of one document shard.
pub(super) fn records(cas: &LocalCas, shard: &ObjectRef) -> Result<Vec<Record>> {
    let bytes = cas.read_small(&shard.sha256, SHARD as u64)?;
    bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()).map(|l| Ok(serde_json::from_slice(l)?)).collect()
}
