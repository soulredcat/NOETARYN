// SPDX-License-Identifier: Apache-2.0
//! A validated tree: its node records checked for order, nesting, ranges
//! and counts, and its canonical chunks.

use crate::identity::canonical;

use super::{invalid, Counts, Node, TreeError, MAX_CHUNK_BYTES};

/// A tree whose records are in pre-order, whose every node's parent is
/// present, whose shard ranges nest and tile the shards, and whose totals
/// are the sums of what is placed below them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    nodes: Vec<Node>,
}

/// An open node during validation: its index and the sums of its children.
struct Open {
    index: usize,
    children: Counts,
}

impl Tree {
    /// Validates node records in pre-order.
    pub fn from_nodes(nodes: Vec<Node>) -> Result<Self, TreeError> {
        let root = nodes.first().ok_or_else(|| super::TreeError("a tree has at least its root".into()))?;
        if !root.path.is_empty() || root.first != 0 {
            return invalid("the first record is not the root");
        }
        let mut stack: Vec<Open> = Vec::new();
        let mut cursor = 0u64;
        for (index, node) in nodes.iter().enumerate() {
            if index > 0 && nodes[index - 1].path >= node.path {
                return invalid(format!("records are not in pre-order at record {index}"));
            }
            while let Some(top) = stack.last() {
                if node.path.starts_with(&nodes[top.index].path) {
                    break;
                }
                close(&nodes, &mut stack, cursor)?;
            }
            if let Some(top) = stack.last() {
                if nodes[top.index].path.len() + 1 != node.path.len() {
                    return invalid(format!("node {index} has no parent record"));
                }
            }
            let own_empty = node.own == Counts::default();
            if node.first != cursor || node.total.shards == 0 || (node.own.shards == 0) != own_empty || node.own.documents < node.own.shards {
                return invalid(format!("node {index} has an inconsistent shard range or counts"));
            }
            cursor += node.own.shards;
            stack.push(Open { index, children: Counts::default() });
        }
        while !stack.is_empty() {
            close(&nodes, &mut stack, cursor)?;
        }
        Ok(Self { nodes })
    }

    /// Parses and validates chunks of node records. Every line must be the
    /// canonical JSON of its record, so a tree has exactly one encoding.
    pub fn decode<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> Result<Self, TreeError> {
        let mut nodes = Vec::new();
        for chunk in chunks {
            if chunk.len() > MAX_CHUNK_BYTES || chunk.last() != Some(&b'\n') {
                return invalid("a chunk exceeds its limit or does not end with a line");
            }
            for line in chunk[..chunk.len() - 1].split(|&b| b == b'\n') {
                let node: Node = canonical::from_canonical_slice(line).map_err(|e| TreeError(format!("record {}: {e}", nodes.len())))?;
                nodes.push(node);
            }
        }
        Self::from_nodes(nodes)
    }

    /// The records as chunks of canonical JSON lines, each at most
    /// [`MAX_CHUNK_BYTES`].
    pub fn encode(&self) -> Result<Vec<Vec<u8>>, TreeError> {
        let mut chunks: Vec<Vec<u8>> = vec![Vec::new()];
        for node in &self.nodes {
            let mut line = canonical::to_canonical_vec(node).map_err(|e| TreeError(e.to_string()))?;
            line.push(b'\n');
            if line.len() > MAX_CHUNK_BYTES {
                return invalid("a node record exceeds the chunk limit");
            }
            let last = chunks.last_mut().expect("at least one chunk");
            if last.len() + line.len() > MAX_CHUNK_BYTES {
                chunks.push(line);
            } else {
                last.extend_from_slice(&line);
            }
        }
        Ok(chunks)
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    /// The length of the longest path.
    pub fn depth(&self) -> usize {
        self.nodes.iter().map(|n| n.path.len()).max().unwrap_or(0)
    }
}

/// Closes the innermost open node: its children's shards must end where
/// its subtree ends, and its total must be its own counts and its children's.
fn close(nodes: &[Node], stack: &mut Vec<Open>, cursor: u64) -> Result<(), TreeError> {
    let open = stack.pop().expect("an open node");
    let node = &nodes[open.index];
    let mut sum = node.own;
    sum.add(&open.children)?;
    if sum != node.total || node.first + node.total.shards != cursor {
        return invalid(format!("the totals of node {} are not the sums of its subtree", open.index));
    }
    if let Some(parent) = stack.last_mut() {
        parent.children.add(&node.total)?;
    }
    Ok(())
}
