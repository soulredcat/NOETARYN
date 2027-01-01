// SPDX-License-Identifier: Apache-2.0
//! Subject labels from the category links of a Wikipedia dump. Categories
//! form a graph with several parents and cycles, so a fixed rule turns it
//! into labels:
//! - a category takes the subject whose root reaches it in the fewest
//!   subcategory steps, within the rule's hops. At equal steps the deeper of
//!   two subjects on one path wins; subjects on different branches leave the
//!   category unassigned, because no name decides between them;
//! - a page takes the deepest subject whose branch holds the rule's majority
//!   of its assigned categories. A page none of whose categories is assigned
//!   is unmapped, and one whose categories no field holds is divided.
//!
//! The result depends only on the dump and the tree, never on thread count.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::subjects::{Hierarchy, LabelRule, SubjectTree};
use crate::Result;

/// The category graph: names, and subcategory edges from parent to child.
#[derive(Debug, Default)]
pub struct Graph {
    names: Vec<String>,
    index: HashMap<String, u32>,
    children: Vec<Vec<u32>>,
    page: Vec<bool>,
}

impl Graph {
    /// The number of a category name in normal form.
    pub fn intern(&mut self, name: &str) -> Result<u32> {
        if let Some(&n) = self.index.get(name) {
            return Ok(n);
        }
        let n = u32::try_from(self.names.len())?;
        self.names.push(name.to_owned());
        self.index.insert(name.to_owned(), n);
        self.children.push(vec![]);
        self.page.push(false);
        Ok(n)
    }

    /// Records the page of category `name` and the parents it links to.
    pub fn category(&mut self, name: &str, parents: &[String]) -> Result<()> {
        let child = self.intern(name)?;
        self.page[child as usize] = true;
        for parent in parents {
            let parent = self.intern(parent)?;
            self.children[parent as usize].push(child);
        }
        Ok(())
    }

    /// Categories named, with or without a page.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Categories that have a page in the dump.
    pub fn pages(&self) -> usize {
        self.page.iter().filter(|&&p| p).count()
    }

    /// The number of a category already named.
    pub fn number(&self, name: &str) -> Option<u32> {
        self.index.get(name).copied()
    }

    pub fn name(&self, category: u32) -> &str {
        &self.names[category as usize]
    }

    /// The categories within `hops` steps below `roots`, with their steps.
    fn reach(&self, roots: &[u32], hops: u32) -> Vec<(u32, u32)> {
        let mut seen = vec![false; self.len()];
        let mut frontier: Vec<u32> = roots.iter().copied().filter(|&r| !std::mem::replace(&mut seen[r as usize], true)).collect();
        let mut reached: Vec<(u32, u32)> = frontier.iter().map(|&r| (r, 0)).collect();
        for steps in 1..=hops {
            let mut next = vec![];
            for &c in &frontier {
                for &k in &self.children[c as usize] {
                    if !std::mem::replace(&mut seen[k as usize], true) {
                        next.push(k);
                        reached.push((k, steps));
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        reached
    }
}

/// The subject of a category and its steps below that subject's root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Assigned {
    pub subject: usize,
    pub hops: u32,
}

#[derive(Debug, Clone, Copy)]
enum Slot {
    Empty,
    One(Assigned),
    Tied(u32),
}

/// The subject of every category of a graph.
#[derive(Debug)]
pub struct Assignment {
    subject: Vec<Option<Assigned>>,
    /// Categories that subjects on different branches reach in equal steps.
    pub ambiguous: usize,
}

impl Assignment {
    pub fn get(&self, category: u32) -> Option<Assigned> {
        self.subject.get(category as usize).copied().flatten()
    }

    /// Assigned categories in graph order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, Assigned)> + '_ {
        (0u32..).zip(&self.subject).filter_map(|(c, a)| a.map(|a| (c, a)))
    }
}

fn merge(h: &Hierarchy, slot: Slot, new: Assigned) -> Slot {
    match slot {
        Slot::Empty => Slot::One(new),
        Slot::One(old) if new.hops != old.hops => Slot::One(if new.hops < old.hops { new } else { old }),
        Slot::One(old) if h.is_ancestor_or_self(old.subject, new.subject) => Slot::One(new),
        Slot::One(old) if h.is_ancestor_or_self(new.subject, old.subject) => Slot::One(old),
        Slot::One(old) => Slot::Tied(old.hops),
        Slot::Tied(hops) if new.hops < hops => Slot::One(new),
        Slot::Tied(_) => slot,
    }
}

/// Assigns every category of `graph` a subject of `tree`. Refused when a
/// root category has no page in the dump, since its subject could never be
/// reached.
pub fn assign(tree: &SubjectTree, h: &Hierarchy, graph: &Graph) -> Result<Assignment> {
    let root = |c: &String| graph.index.get(c).copied().filter(|&n| graph.page[n as usize]);
    let missing: Vec<&str> = tree.subjects.iter().flat_map(|s| &s.categories).filter(|c| root(c).is_none()).map(String::as_str).collect();
    if !missing.is_empty() {
        return Err(format!("the dump has no page for the root categories {}", missing.join(", ")).into());
    }
    let reached: Vec<Vec<(u32, u32)>> = tree
        .subjects
        .par_iter()
        .map(|s| graph.reach(&s.categories.iter().filter_map(root).collect::<Vec<_>>(), tree.rule.hops))
        .collect();
    let mut slots = vec![Slot::Empty; graph.len()];
    for (subject, list) in reached.iter().enumerate() {
        for &(c, hops) in list {
            slots[c as usize] = merge(h, slots[c as usize], Assigned { subject, hops });
        }
    }
    let ambiguous = slots.iter().filter(|s| matches!(s, Slot::Tied(_))).count();
    let subject = slots.into_iter().map(|s| if let Slot::One(a) = s { Some(a) } else { None }).collect();
    Ok(Assignment { subject, ambiguous })
}

/// The subject label of a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    /// None of the page's categories has a subject.
    Unmapped,
    /// No field holds the majority of the page's assigned categories.
    Divided,
    Subject(usize),
}

/// The label of a page in `categories`, each counted once.
pub fn label(rule: &LabelRule, h: &Hierarchy, assignment: &Assignment, categories: &[u32]) -> Label {
    let mut distinct = categories.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let mut mass: HashMap<usize, u64> = HashMap::new();
    let mut total = 0u64;
    for a in distinct.into_iter().filter_map(|c| assignment.get(c)) {
        total += 1;
        h.ancestors(a.subject).for_each(|n| *mass.entry(n).or_default() += 1);
    }
    if total == 0 {
        return Label::Unmapped;
    }
    let [num, den] = rule.majority.map(u64::from);
    let holds = |n: &&usize| mass.get(n).is_some_and(|&m| m * den >= total * num);
    let (mut level, mut placed) = (&h.fields, None);
    while let Some(&n) = level.iter().find(holds) {
        placed = Some(n);
        level = &h.children[n];
    }
    placed.map_or(Label::Divided, Label::Subject)
}
