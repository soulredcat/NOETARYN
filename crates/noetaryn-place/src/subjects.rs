// SPDX-License-Identifier: Apache-2.0
//! The reviewed subject tree: a canonical JSON document (RFC 8785) whose
//! SHA-256 is its identity. Every subject names its parent, or none for a
//! field, and the Wikipedia categories that root it. The label rule says how
//! many subcategory steps a category may lie below a root, and what share of
//! a page's categories its subject must hold. A new tree or rule is a new
//! version, and labels drawn under an old one stay as they are.

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::Result;

/// The format of a subject tree.
pub const FORMAT: &str = "noetaryn.subjects/1";
const MAX_SUBJECTS: usize = 1 << 15;
const MAX_HOPS: u32 = 16;
/// MediaWiki's limit on the bytes of a title.
const MAX_TITLE_BYTES: usize = 255;
/// The subject of documents that no level of a placer certifies.
const RESERVED: &str = "unplaced";

/// How category links become subject labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelRule {
    /// The most subcategory steps from a root category to a category that
    /// takes the root's subject.
    pub hops: u32,
    /// The share, as numerator and denominator, of a page's mapped categories
    /// that its subject must hold. It is more than one half, so at most one
    /// child of a subject qualifies.
    pub majority: [u32; 2],
}

/// One subject of the tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subject {
    pub id: String,
    /// The parent subject, declared earlier in the tree; none for a field.
    pub parent: Option<String>,
    /// Category names in normal form (`category_name`), each rooting only
    /// this subject.
    pub categories: Vec<String>,
}

/// A versioned subject tree and its label rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubjectTree {
    pub format: String,
    pub id: String,
    pub rule: LabelRule,
    pub subjects: Vec<Subject>,
}

/// The validated structure of a tree, by subject index.
#[derive(Debug, Clone)]
pub struct Hierarchy {
    pub parent: Vec<Option<usize>>,
    pub children: Vec<Vec<usize>>,
    /// The subjects without a parent, in tree order.
    pub fields: Vec<usize>,
    /// 1 for a field.
    pub depth: Vec<usize>,
}

impl Hierarchy {
    /// The subject and its ancestors, nearest first.
    pub fn ancestors(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(node), |&n| self.parent[n])
    }

    pub fn is_ancestor_or_self(&self, ancestor: usize, node: usize) -> bool {
        self.ancestors(node).any(|n| n == ancestor)
    }
}

/// The normal form of a category or page name, as MediaWiki compares titles:
/// underscores are spaces, runs of white space are one space, and the first
/// letter is upper case. None for an empty or invalid title.
pub fn category_name(raw: &str) -> Option<String> {
    let joined = raw.split(|c: char| c == '_' || c.is_whitespace()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    let mut chars = joined.chars();
    let mut name: String = chars.next()?.to_uppercase().collect();
    name.push_str(chars.as_str());
    let invalid = name.len() > MAX_TITLE_BYTES || name.contains(['#', '<', '>', '[', ']', '{', '}', '|']) || name.chars().any(char::is_control);
    (!invalid).then_some(name)
}

fn valid_id(id: &str, separator: char) -> bool {
    let mut chars = id.chars();
    id.len() <= 32
        && chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == separator)
}

impl SubjectTree {
    /// Subject tree 1: fourteen fields and their branches, rooted in the
    /// categories of the English Wikipedia.
    pub fn subjects1() -> Self {
        crate::subjects1::tree()
    }

    /// Validates the tree and returns its structure.
    pub fn hierarchy(&self) -> Result<Hierarchy> {
        let rule = &self.rule;
        let [num, den] = rule.majority;
        if self.format != FORMAT || !valid_id(&self.id, '-') || !(1..=MAX_HOPS).contains(&rule.hops) || num > den || 2 * u64::from(num) <= u64::from(den) {
            return Err("subject tree: invalid format, identity or label rule".into());
        }
        if self.subjects.is_empty() || self.subjects.len() > MAX_SUBJECTS {
            return Err("subject tree: it needs between one and 32768 subjects".into());
        }
        let mut index = std::collections::HashMap::new();
        let mut categories = std::collections::HashSet::new();
        let mut h = Hierarchy { parent: vec![], children: vec![], fields: vec![], depth: vec![] };
        for (n, subject) in self.subjects.iter().enumerate() {
            if !valid_id(&subject.id, '_') || subject.id == RESERVED || index.insert(subject.id.as_str(), n).is_some() {
                return Err(format!("subject tree: invalid or repeated subject {:?}", subject.id).into());
            }
            let parent = match &subject.parent {
                None => None,
                Some(p) => Some(*index.get(p.as_str()).filter(|&&i| i != n).ok_or_else(|| format!("subject tree: {p:?} is not declared before {:?}", subject.id))?),
            };
            let normal = |c: &String| category_name(c).as_ref() == Some(c);
            if subject.categories.is_empty() || !subject.categories.iter().all(|c| normal(c) && categories.insert(c.as_str())) {
                return Err(format!("subject tree: {:?} needs categories in normal form that root no other subject", subject.id).into());
            }
            h.parent.push(parent);
            h.children.push(vec![]);
            h.depth.push(parent.map_or(1, |p| h.depth[p] + 1));
            match parent {
                Some(p) => h.children[p].push(n),
                None => h.fields.push(n),
            }
        }
        Ok(h)
    }

    /// The canonical bytes of the tree.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.hierarchy()?;
        Ok(canonical::to_canonical_vec(self)?)
    }

    /// Parses canonical bytes only.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let tree: Self = canonical::from_canonical_slice(bytes)?;
        tree.hierarchy()?;
        Ok(tree)
    }

    /// The tree's identity: the SHA-256 of its canonical bytes.
    pub fn digest(&self) -> Result<Digest> {
        Ok(Digest::of(&self.canonical_bytes()?))
    }

    /// The subject identities from the field down to `node`.
    pub fn path(&self, h: &Hierarchy, node: usize) -> Vec<&str> {
        let mut path: Vec<&str> = h.ancestors(node).map(|n| self.subjects[n].id.as_str()).collect();
        path.reverse();
        path
    }
}
