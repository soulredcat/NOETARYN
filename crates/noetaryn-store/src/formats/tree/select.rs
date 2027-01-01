// SPDX-License-Identifier: Apache-2.0
//! Selections of a tree: constraints `name=v1,v2` on facets. A node is
//! selected when, for every constrained name, its path holds a facet of
//! that name with one of the listed values. Values of one name are
//! alternatives; names are all required. A facet anywhere on the path
//! counts, so `topic=physics` selects every subtopic of physics, and
//! `kind=wikipedia` selects Wikipedia whatever the levels above it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{invalid, Counts, Facet, Node, Tree, TreeError};

/// A validated selection; the empty selection takes the whole tree.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BTreeMap<String, BTreeSet<String>>", into = "BTreeMap<String, BTreeSet<String>>")]
pub struct Selection {
    facets: BTreeMap<String, BTreeSet<String>>,
}

impl Selection {
    /// Parses constraints such as `form=article` or `kind=wikipedia,dolly`.
    /// Repeated names add alternatives.
    pub fn parse<S: AsRef<str>>(constraints: &[S]) -> Result<Self, TreeError> {
        let mut facets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for c in constraints {
            let c = c.as_ref();
            let (name, values) = c.split_once('=').ok_or_else(|| TreeError(format!("selection {c:?} is not name=value[,value]")))?;
            for value in values.split(',') {
                let f = Facet::new(name, value)?;
                facets.entry(f.name().to_owned()).or_default().insert(f.value().to_owned());
            }
        }
        Ok(Self { facets })
    }

    /// True for the selection of the whole tree.
    pub fn is_all(&self) -> bool {
        self.facets.is_empty()
    }

    /// This selection narrowed to nodes with `name=value`.
    pub fn restrict(&self, name: &str, value: &str) -> Result<Self, TreeError> {
        let f = Facet::new(name, value)?;
        let mut facets = self.facets.clone();
        let entry = facets.entry(f.name().to_owned()).or_insert_with(|| BTreeSet::from([f.value().to_owned()]));
        entry.retain(|v| v == f.value());
        Ok(Self { facets })
    }

    /// Whether a path satisfies every constraint.
    pub fn matches(&self, path: &[Facet]) -> bool {
        self.facets.iter().all(|(name, values)| path.iter().any(|f| f.name() == name && values.contains(f.value())))
    }

    /// The selected nodes that hold shards of their own, in tree order,
    /// and what they hold together. Fails when a constrained name or value
    /// occurs nowhere in the tree, or when nothing is selected.
    pub fn nodes<'t>(&self, tree: &'t Tree) -> Result<(Vec<&'t Node>, Counts), TreeError> {
        let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
        let (mut chosen, mut sum) = (Vec::new(), Counts::default());
        for node in tree.nodes() {
            if let Some(f) = node.path.last() {
                seen.insert((f.name(), f.value()));
            }
            if node.own.shards > 0 && self.matches(&node.path) {
                sum.add(&node.own)?;
                chosen.push(node);
            }
        }
        for (name, values) in &self.facets {
            if let Some(v) = values.iter().find(|v| !seen.contains(&(name.as_str(), v.as_str()))) {
                return invalid(format!("the tree has no facet {name}={v}"));
            }
        }
        if chosen.is_empty() {
            return invalid("the selection takes no shard of the tree");
        }
        Ok((chosen, sum))
    }
}

impl TryFrom<BTreeMap<String, BTreeSet<String>>> for Selection {
    type Error = TreeError;
    fn try_from(facets: BTreeMap<String, BTreeSet<String>>) -> Result<Self, TreeError> {
        for (name, values) in &facets {
            if values.is_empty() {
                return invalid(format!("the selection of {name} lists no value"));
            }
            for v in values {
                Facet::new(name, v)?;
            }
        }
        Ok(Self { facets })
    }
}

impl From<Selection> for BTreeMap<String, BTreeSet<String>> {
    fn from(s: Selection) -> Self {
        s.facets
    }
}
