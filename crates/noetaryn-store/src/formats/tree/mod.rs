// SPDX-License-Identifier: Apache-2.0
//! Knowledge trees (format `noetaryn.tree/1`): the hierarchy the shards of a
//! token manifest are placed in, with no fixed depth, breadth or set of
//! facets.
//!
//! A *facet* is one level of a path, `name=value`, such as `form=article`
//! or `kind=wikipedia`. The pipeline places every document at a path of
//! facets, and every shard holds documents of one path. A *node* exists for
//! every path and every prefix of one, down to the root (the empty path).
//! The same facet name may repeat along a path, so a topic can have
//! subtopics to any depth.
//!
//! The tree is stored as JSON Lines, one canonical JSON node record per
//! line, in pre-order: paths in increasing order, so a node precedes its
//! descendants and every subtree is one contiguous run of records. Its
//! shards are in the same order: a node's own shards come first, then those
//! of its children. A node therefore covers the contiguous shard range
//! `first..first + total.shards`, and a selection of nodes is a set of
//! ranges that a reader can map without touching any other shard. Records
//! are split into chunks of at most [`MAX_CHUNK_BYTES`], so the number of
//! nodes is bounded by nothing but storage.

mod build;
mod read;
mod select;
mod stored;
#[cfg(test)]
mod tests;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

pub use build::TreeBuilder;
pub use read::Tree;
pub use select::Selection;
pub use stored::{load_tree, store_chunks};

/// Format of the node records.
pub const TREE_FORMAT: &str = "noetaryn.tree/1";
/// Role of the manifest leaves that hold the node records.
pub const TREE_ROLE: &str = "tree";
/// Largest chunk of node records; a chunk ends at a line boundary.
pub const MAX_CHUNK_BYTES: usize = 8 << 20;
const MAX_NAME: usize = 64;
const MAX_VALUE: usize = 256;

#[derive(Debug, thiserror::Error)]
#[error("knowledge tree: {0}")]
pub struct TreeError(pub String);

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T, TreeError> {
    Err(TreeError(msg.into()))
}

/// One level of a path. A name is `[a-z][a-z0-9_]*` of at most 64 bytes;
/// a value is at most 256 bytes of printable text without `=` or `,`,
/// which the selection syntax uses.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Facet {
    name: String,
    value: String,
}

impl Facet {
    pub fn new(name: &str, value: &str) -> Result<Self, TreeError> {
        let mut chars = name.chars();
        let name_ok = name.len() <= MAX_NAME
            && chars.next().is_some_and(|c| c.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        let value_ok = !value.is_empty()
            && value.len() <= MAX_VALUE
            && value.trim() == value
            && !value.chars().any(|c| c.is_control() || c == '=' || c == ',');
        if !name_ok || !value_ok {
            return invalid(format!("facet {name:?}={value:?} is not a valid name and value"));
        }
        Ok(Self { name: name.into(), value: value.into() })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn value(&self) -> &str {
        &self.value
    }
}

impl FromStr for Facet {
    type Err = TreeError;
    fn from_str(s: &str) -> Result<Self, TreeError> {
        let (name, value) = s.split_once('=').ok_or_else(|| TreeError(format!("facet {s:?} is not name=value")))?;
        Self::new(name, value)
    }
}

impl TryFrom<String> for Facet {
    type Error = TreeError;
    fn try_from(s: String) -> Result<Self, TreeError> {
        s.parse()
    }
}

impl From<Facet> for String {
    fn from(f: Facet) -> String {
        f.to_string()
    }
}

impl fmt::Display for Facet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={}", self.name, self.value)
    }
}

/// What a node holds: shards, documents, tokens and the stored bytes of the shards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub shards: u64,
    pub documents: u64,
    pub tokens: u64,
    pub bytes: u64,
}

impl Counts {
    pub(crate) fn add(&mut self, other: &Counts) -> Result<(), TreeError> {
        let sum = |a: u64, b: u64| a.checked_add(b).filter(|s| *s <= crate::identity::canonical::MAX_SAFE_INTEGER);
        match (sum(self.shards, other.shards), sum(self.documents, other.documents), sum(self.tokens, other.tokens), sum(self.bytes, other.bytes)) {
            (Some(shards), Some(documents), Some(tokens), Some(bytes)) => {
                *self = Counts { shards, documents, tokens, bytes };
                Ok(())
            }
            _ => invalid("counts overflow"),
        }
    }
}

/// One node record: its path, the first shard of its subtree, what is
/// placed at the node itself (`own`, the shards `first..first + own.shards`)
/// and what its whole subtree holds (`total`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub path: Vec<Facet>,
    pub first: u64,
    pub own: Counts,
    pub total: Counts,
}

impl Node {
    /// The shards placed at this node itself.
    pub fn own_shards(&self) -> std::ops::Range<u64> {
        self.first..self.first + self.own.shards
    }

    /// The shards of the whole subtree.
    pub fn subtree(&self) -> std::ops::Range<u64> {
        self.first..self.first + self.total.shards
    }
}
