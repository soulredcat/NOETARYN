// SPDX-License-Identifier: Apache-2.0
//! Reading a pool: a segmented dataset manifest whose leaves are UTF-8 JSONL
//! shards of normalized documents (pipeline.rs): split "unsplit" as ingested,
//! or "train" once the evaluator's hold-out is removed (split.rs).

use noetaryn_store::manifest::{walk_leaves, MAX_MANIFEST_BYTES};
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::{Document, DOCUMENT_ROLES};

use crate::pipeline::SHARD;
use crate::source::Result;

pub(super) fn manifest(cas: &LocalCas, digest: &Digest) -> Result<Manifest> {
    Ok(Manifest::decode_verified(&cas.read_small(digest, MAX_MANIFEST_BYTES as u64)?, digest)?)
}

/// The document shards (articles and dialogues) of a pool of `split`, in order.
pub(crate) fn shards(cas: &LocalCas, pool: &Digest, split: &str) -> Result<Vec<ObjectRef>> {
    let root = manifest(cas, pool)?;
    let attr = |k: &str| root.attributes.get(k).map(String::as_str);
    if root.kind != ManifestKind::Dataset || attr("encoding") != Some("utf8-jsonl") || attr("split") != Some(split) {
        return Err(format!("{pool} is not a UTF-8 JSONL dataset with split {split:?}").into());
    }
    let mut out = Vec::new();
    walk_leaves(&root, &mut |d: &Digest| manifest(cas, d), &mut |r: &ObjectRef| {
        if DOCUMENT_ROLES.contains(&r.role.as_str()) {
            out.push(r.clone());
        }
        Ok(())
    })?;
    if out.is_empty() {
        return Err("the pool holds no document shard".into());
    }
    Ok(out)
}

/// The documents of one document shard.
pub(crate) fn records(cas: &LocalCas, shard: &ObjectRef) -> Result<Vec<Document>> {
    Document::parse_shard(&cas.read_small(&shard.sha256, SHARD as u64)?)
}
