// SPDX-License-Identifier: Apache-2.0
//! Building a tree: shards are placed at paths in any order; the builder
//! orders them in pre-order and derives every node and its counts.

use std::collections::BTreeMap;

use crate::ObjectRef;

use super::{invalid, Counts, Facet, Node, Tree, TreeError};

/// Collects placed shards by path.
#[derive(Debug, Default)]
pub struct TreeBuilder {
    groups: BTreeMap<Vec<Facet>, Vec<(ObjectRef, Counts)>>,
}

impl TreeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Places `shard`, which holds `documents` documents and `tokens`
    /// tokens, at `path`. Shards of one path keep the order of placement.
    pub fn place(&mut self, path: Vec<Facet>, shard: ObjectRef, documents: u64, tokens: u64) -> Result<(), TreeError> {
        if documents == 0 {
            return invalid("a placed shard holds at least one document");
        }
        let counts = Counts { shards: 1, documents, tokens, bytes: shard.bytes };
        self.groups.entry(path).or_default().push((shard, counts));
        Ok(())
    }

    /// The tree and its shards in tree order. Fails when nothing was placed.
    pub fn finish(self) -> Result<(Tree, Vec<ObjectRef>), TreeError> {
        if self.groups.is_empty() {
            return invalid("a tree needs at least one shard");
        }
        let mut own: BTreeMap<Vec<Facet>, Counts> = BTreeMap::new();
        let mut total: BTreeMap<Vec<Facet>, Counts> = BTreeMap::new();
        for (path, shards) in &self.groups {
            let mut sum = Counts::default();
            for (_, c) in shards {
                sum.add(c)?;
            }
            own.insert(path.clone(), sum);
            for depth in 0..=path.len() {
                total.entry(path[..depth].to_vec()).or_default().add(&sum)?;
            }
        }
        let mut groups = self.groups;
        let (mut nodes, mut ordered) = (Vec::with_capacity(total.len()), Vec::new());
        // Sorted paths are in pre-order, so every subtree's shards are contiguous.
        for (path, total) in total {
            let first = ordered.len() as u64;
            ordered.extend(groups.remove(&path).unwrap_or_default().into_iter().map(|(r, _)| r));
            let own = own.get(&path).copied().unwrap_or_default();
            nodes.push(Node { path, first, own, total });
        }
        Ok((Tree::from_nodes(nodes)?, ordered))
    }
}
