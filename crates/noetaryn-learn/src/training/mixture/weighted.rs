// SPDX-License-Identifier: Apache-2.0
//! The weighted rule: shares given at nodes of the tree a run cuts, the
//! natural rule below and beside them, and epoch caps applied node by node.
//!
//! A branch name is the `facet=value` parts of the run's facets, in order,
//! so its leading parts name the nodes above it. Shares go down from the
//! root: every node's windows go to its children, a given child taking its
//! share and the others what the given leave, in proportion to their
//! tokens. At every node the children's shares are capped by what their
//! branches may still take ([`rule::capped`]), so a capped node's excess
//! stays with its siblings and leaves its parent only when they are capped
//! too. When every branch together has less room than the windows to come,
//! every branch gets its room rescaled, as under the other rules.

use std::collections::{BTreeMap, BTreeSet};

use super::{rule, NodeShare};

/// Slack for sums of shares written as decimals, such as 0.1 + 0.2.
const SLACK: f64 = 1e-9;

fn label(node: &str) -> String {
    if node.is_empty() { "the root".into() } else { format!("{node:?}") }
}

/// Checks the given shares against the facets `by` of the cut: every node
/// is one to `by.len()` parts `facet=value` naming the facets of `by` in
/// their order, no node is given twice, every share lies in (0, 1], and no
/// node's given children together take more than all of it.
pub(super) fn validate(by: &[String], shares: &[NodeShare]) -> Result<(), String> {
    if shares.is_empty() {
        return Err("a weighted mixture gives at least one share".into());
    }
    let (mut seen, mut given) = (BTreeSet::new(), BTreeMap::<String, f64>::new());
    for s in shares {
        let parts: Vec<&str> = s.node.split(',').collect();
        let named = parts.len() <= by.len() && parts.iter().zip(by).all(|(part, facet)| {
            part.split_once('=').is_some_and(|(name, value)| name == facet && !value.is_empty() && !value.contains('='))
        });
        if !named {
            return Err(format!("node {:?} is not facet=value parts of the cut {by:?}, in its order", s.node));
        }
        if !(s.share > 0.0 && s.share <= 1.0) {
            return Err(format!("the share of {:?} must lie in (0, 1]", s.node));
        }
        if !seen.insert(s.node.as_str()) {
            return Err(format!("node {:?} is given twice", s.node));
        }
        *given.entry(parts[..parts.len() - 1].join(",")).or_default() += s.share;
    }
    match given.iter().find(|(_, &sum)| sum > 1.0 + SLACK) {
        Some((parent, sum)) => Err(format!("the children of {} are given {sum}, more than all of it", label(parent))),
        None => Ok(()),
    }
}

/// The cut tree: every branch's parts, tokens and room, and the shares.
struct Tree<'a> {
    parts: Vec<Vec<&'a str>>,
    tokens: &'a [u64],
    caps: &'a [f64],
    given: BTreeMap<&'a str, f64>,
}

/// The share of every branch, named `names` with `tokens` each, of the
/// windows to come under the `given` shares and within `caps`, the largest
/// share every branch may still take. Refused when the names are not all
/// of one depth, when a given node names no branch or holds no tokens, or
/// when what a node's given children leave has no other child with tokens
/// to go to.
pub(super) fn shares(names: &[String], tokens: &[u64], given: &[NodeShare], caps: &[f64]) -> Result<Vec<f64>, String> {
    let tree = Tree {
        parts: names.iter().map(|n| n.split(',').collect()).collect(),
        tokens,
        caps,
        given: given.iter().map(|s| (s.node.as_str(), s.share)).collect(),
    };
    if tree.parts.iter().any(|p| p.len() != tree.parts[0].len()) {
        return Err("the branch names are cut at different depths".into());
    }
    let nodes: BTreeSet<String> = tree.parts.iter().flat_map(|p| (1..=p.len()).map(|d| p[..d].join(","))).collect();
    if let Some(missing) = tree.given.keys().find(|n| !nodes.contains(**n)) {
        return Err(format!("node {missing:?} names no branch of the run"));
    }
    let mut out = vec![0.0; names.len()];
    let all: Vec<usize> = (0..names.len()).collect();
    split(&tree, &all, 0, 1.0, &mut out)?;
    Ok(out)
}

/// Gives the `mass` of the node at `depth` that holds the branches
/// `members` to its children, and on down to the branches.
fn split(tree: &Tree, members: &[usize], depth: usize, mass: f64, out: &mut [f64]) -> Result<(), String> {
    if let [only] = members {
        if tree.parts[*only].len() == depth {
            out[*only] = mass;
            return Ok(());
        }
    }
    let mut children: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &i in members {
        children.entry(tree.parts[i][..=depth].join(",")).or_default().push(i);
    }
    let tokens = |m: &[usize]| m.iter().map(|&i| tree.tokens[i]).sum::<u64>();
    let given: Vec<Option<f64>> = children.keys().map(|n| tree.given.get(n.as_str()).copied()).collect();
    if let Some((name, _)) = children.iter().zip(&given).find(|((_, m), g)| g.is_some() && tokens(m) == 0) {
        return Err(format!("node {name:?} is given a share but holds no tokens"));
    }
    let left = 1.0 - given.iter().flatten().sum::<f64>();
    let free: u64 = children.values().zip(&given).filter(|(_, g)| g.is_none()).map(|(m, _)| tokens(m)).sum();
    if left > SLACK && free == 0 {
        let node = tree.parts[members[0]][..depth].join(",");
        return Err(format!("the shares under {} leave {left} to no branch with tokens", label(&node)));
    }
    let want: Vec<f64> = children.values().zip(&given)
        .map(|(m, g)| g.unwrap_or(if free > 0 { left.max(0.0) * tokens(m) as f64 / free as f64 } else { 0.0 }))
        .collect();
    let room: Vec<f64> = children.values().map(|m| m.iter().map(|&i| tree.caps[i]).sum::<f64>() / mass.max(f64::MIN_POSITIVE)).collect();
    let split_up = if mass > 0.0 { rule::capped(&want, &room) } else { vec![0.0; want.len()] };
    for (m, share) in children.values().zip(split_up) {
        split(tree, m, depth + 1, mass * share, out)?;
    }
    Ok(())
}
