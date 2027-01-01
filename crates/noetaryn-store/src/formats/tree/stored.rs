// SPDX-License-Identifier: Apache-2.0
//! A tree in the object store: its chunks lead the leaves of a manifest, as
//! leaves of role [`TREE_ROLE`], and the shards follow in tree order. The
//! catalog then publishes, verifies and checks the rights of the chunks
//! like every other leaf.

use crate::{ObjectRef, ObjectStore};

use super::{invalid, Tree, TreeError, MAX_CHUNK_BYTES, TREE_ROLE};

/// Stores the tree's chunks and returns their leaves.
pub fn store_chunks(store: &dyn ObjectStore, tree: &Tree) -> Result<Vec<ObjectRef>, TreeError> {
    tree.encode()?
        .iter()
        .map(|chunk| {
            let r = store.put_bytes(chunk).map_err(|e| TreeError(e.to_string()))?;
            Ok(ObjectRef { role: TREE_ROLE.into(), sha256: r.digest, bytes: r.bytes })
        })
        .collect()
}

/// Reads the tree from the leading leaves of a manifest and returns it with
/// the shard leaves. Every chunk is read verified; the shards must be as
/// many as the tree places, none of them of the tree's role, and the stored
/// bytes of each node's own shards must be what the tree records.
pub fn load_tree(store: &dyn ObjectStore, mut leaves: Vec<ObjectRef>) -> Result<(Tree, Vec<ObjectRef>), TreeError> {
    let count = leaves.iter().take_while(|r| r.role == TREE_ROLE).count();
    let shards = leaves.split_off(count);
    let chunks = leaves
        .iter()
        .map(|r| store.read_small(&r.sha256, MAX_CHUNK_BYTES as u64).map_err(|e| TreeError(e.to_string())))
        .collect::<Result<Vec<_>, _>>()?;
    let tree = Tree::decode(chunks.iter().map(Vec::as_slice))?;
    if shards.len() as u64 != tree.root().total.shards || shards.iter().any(|r| r.role == TREE_ROLE) {
        return invalid("the manifest's shards are not the ones its tree places");
    }
    for node in tree.nodes() {
        let range = node.own_shards();
        let bytes: u64 = shards[range.start as usize..range.end as usize].iter().map(|r| r.bytes).sum();
        if bytes != node.own.bytes {
            return invalid("a node's shards do not hold the bytes its record names");
        }
    }
    Ok((tree, shards))
}
