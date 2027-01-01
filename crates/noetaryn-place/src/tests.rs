// SPDX-License-Identifier: Apache-2.0
//! The subject tree's validation and identity, category names, the
//! assignment of categories to subjects and page labels.

use crate::{assign, category_name, label, Graph, Label, LabelRule, Subject, SubjectTree};

fn subject(id: &str, parent: Option<&str>, categories: &[&str]) -> Subject {
    Subject { id: id.into(), parent: parent.map(Into::into), categories: categories.iter().map(|&c| c.into()).collect() }
}

/// Fields `a` and `b`, and `a1` below `a`, with two hops and a two-thirds majority.
fn small() -> SubjectTree {
    SubjectTree {
        format: crate::FORMAT.into(),
        id: "test-1".into(),
        rule: LabelRule { hops: 2, majority: [2, 3] },
        subjects: vec![subject("a", None, &["Alpha"]), subject("b", None, &["Beta"]), subject("a1", Some("a"), &["Alpha one"])],
    }
}

/// Category pages as (name, parents), in the given order.
fn graph(pages: &[(&str, &[&str])]) -> Graph {
    let mut g = Graph::default();
    for (name, parents) in pages {
        g.category(name, &parents.iter().map(|&p| p.to_string()).collect::<Vec<_>>()).unwrap();
    }
    g
}

const PAGES: &[(&str, &[&str])] = &[
    ("Alpha", &["Deep"]),
    ("Beta", &[]),
    ("Alpha one", &["Alpha"]),
    ("Deep", &["Alpha one"]),
    ("Shared", &["Alpha", "Beta"]),
    ("On a path", &["Alpha", "Alpha one"]),
    ("B one", &["Beta"]),
    ("B two", &["B one"]),
    ("B three", &["B two"]),
];

#[test]
fn subject_tree_1_is_valid_canonical_and_pinned() {
    let tree = SubjectTree::subjects1();
    let h = tree.hierarchy().unwrap();
    assert_eq!((tree.subjects.len(), h.fields.len(), h.depth.iter().max()), (108, 14, Some(&3)));
    let bytes = tree.canonical_bytes().unwrap();
    assert_eq!(SubjectTree::parse(&bytes).unwrap(), tree);
    assert!(SubjectTree::parse(serde_json::to_string_pretty(&tree).unwrap().as_bytes()).is_err(), "canonical bytes only");
    assert_eq!(tree.digest().unwrap().to_hex(), "3417b427a3dec92c1f2a938024a5a8d0ab32ce3e938170301f93a873d2c84f9a");
    let n = tree.subjects.iter().position(|s| s.id == "linear_algebra").unwrap();
    assert_eq!(tree.path(&h, n), ["mathematics", "algebra", "linear_algebra"]);
}

#[test]
fn trees_refuse_malformed_subjects_and_rules() {
    assert!(small().hierarchy().is_ok());
    let edits: [fn(&mut SubjectTree); 13] = [
        |t| t.format = "noetaryn.subjects/0".into(),
        |t| t.id = "Test".into(),
        |t| t.rule.hops = 0,
        |t| t.rule.majority = [1, 2],
        |t| t.rule.majority = [3, 2],
        |t| t.subjects[1].id = "a".into(),
        |t| t.subjects[1].id = "unplaced".into(),
        |t| t.subjects.swap(0, 2),
        |t| t.subjects[2].parent = Some("a1".into()),
        |t| t.subjects[1].categories[0] = "beta".into(),
        |t| t.subjects[1].categories[0] = "Alpha".into(),
        |t| t.subjects[1].categories.clear(),
        |t| t.subjects.clear(),
    ];
    for (n, edit) in edits.iter().enumerate() {
        let mut tree = small();
        edit(&mut tree);
        assert!(tree.hierarchy().is_err(), "edit {n} was accepted");
    }
}

#[test]
fn category_names_take_the_normal_form_of_mediawiki_titles() {
    assert_eq!(category_name("quantum_mechanics").as_deref(), Some("Quantum mechanics"));
    assert_eq!(category_name("  Quantum \t mechanics ").as_deref(), Some("Quantum mechanics"));
    assert_eq!(category_name("ébène").as_deref(), Some("Ébène"));
    for invalid in ["", " _ ", "a|b", "a#b", "[[a]]", &"a".repeat(256)] {
        assert_eq!(category_name(invalid), None, "{invalid:?}");
    }
}

#[test]
fn categories_take_the_nearest_subject_and_ties_across_branches_stay_unassigned() {
    let tree = small();
    let h = tree.hierarchy().unwrap();
    let g = graph(PAGES);
    let a = assign(&tree, &h, &g).unwrap();
    let of = |name: &str| g.number(name).and_then(|c| a.get(c)).map(|x| (tree.subjects[x.subject].id.as_str(), x.hops));
    assert_eq!(of("Alpha"), Some(("a", 0)));
    assert_eq!(of("Alpha one"), Some(("a1", 0)));
    assert_eq!(of("Deep"), Some(("a1", 1)), "nearer to a1 than to a, through a cycle");
    assert_eq!(of("On a path"), Some(("a1", 1)), "equal steps on one path: the deeper subject");
    assert_eq!(of("Shared"), None, "equal steps on two branches");
    assert_eq!((of("B two"), of("B three")), (Some(("b", 2)), None), "within the rule's hops only");
    assert_eq!(a.ambiguous, 1);
    let mut reversed = PAGES.to_vec();
    reversed.reverse();
    let g2 = graph(&reversed);
    let a2 = assign(&tree, &h, &g2).unwrap();
    let named = |g: &Graph, a: &crate::Assignment| {
        let mut v: Vec<_> = a.iter().map(|(c, x)| (g.name(c).to_owned(), x)).collect();
        v.sort_by(|x, y| x.0.cmp(&y.0));
        v
    };
    assert_eq!(named(&g, &a), named(&g2, &a2), "the order of the dump does not matter");
    let mut missing = graph(&PAGES[1..]);
    missing.intern("Alpha").unwrap();
    assert!(assign(&tree, &h, &missing).is_err(), "a root category without a page");
}

#[test]
fn pages_take_the_deepest_subject_holding_the_majority() {
    let tree = small();
    let h = tree.hierarchy().unwrap();
    let mut g = graph(PAGES);
    let a = assign(&tree, &h, &g).unwrap();
    let mut page = |names: &[&str]| {
        let ids: Vec<u32> = names.iter().map(|n| g.intern(n).unwrap()).collect();
        match label(&tree.rule, &h, &a, &ids) {
            Label::Subject(n) => tree.subjects[n].id.clone(),
            other => format!("{other:?}"),
        }
    };
    assert_eq!(page(&["Alpha one", "Deep", "On a path"]), "a1");
    assert_eq!(page(&["Alpha one", "Alpha", "Beta"]), "a", "two thirds reach a, one third a1");
    assert_eq!(page(&["Alpha one", "Alpha one", "Beta"]), "Divided", "a category counts once");
    assert_eq!(page(&["Shared", "Alpha one"]), "a1", "unassigned categories do not vote");
    assert_eq!(page(&["Shared", "Unknown"]), "Unmapped");
    assert_eq!(page(&[]), "Unmapped");
}
