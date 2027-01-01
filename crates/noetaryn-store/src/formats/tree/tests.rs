// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{Digest, ObjectRef};

fn path(facets: &[&str]) -> Vec<Facet> {
    facets.iter().map(|f| f.parse().unwrap()).collect()
}

fn shard(n: u64) -> ObjectRef {
    ObjectRef { role: "articles".into(), sha256: Digest::of(&n.to_le_bytes()), bytes: 100 + n }
}

/// Shards placed out of order at paths of different depths, with a topic
/// that has a subtopic and documents placed at the inner node itself.
fn sample() -> (Tree, Vec<ObjectRef>) {
    let mut b = TreeBuilder::new();
    let places: [(&[&str], u64); 6] = [
        (&["form=dialogue", "kind=oasst2"], 1),
        (&["form=article", "kind=wikipedia", "topic=physics", "topic=optics"], 2),
        (&["form=article", "kind=wikipedia", "topic=physics"], 3),
        (&["form=article", "kind=dolly"], 4),
        (&["form=article", "kind=wikipedia", "topic=physics", "topic=optics"], 5),
        (&["form=article", "kind=wikipedia", "topic=history"], 6),
    ];
    for (p, n) in places {
        b.place(path(p), shard(n), n, 10 * n).unwrap();
    }
    b.finish().unwrap()
}

#[test]
fn builder_orders_shards_in_pre_order_with_nested_ranges() {
    let (tree, shards) = sample();
    let order: Vec<u64> = shards.iter().map(|s| s.bytes - 100).collect();
    assert_eq!(order, [4, 6, 3, 2, 5, 1], "dolly, history, physics itself, optics in placement order, then dialogues");
    let root = tree.root();
    assert_eq!((root.total.shards, root.total.documents, root.total.tokens), (6, 21, 210));
    assert_eq!(tree.depth(), 4);
    let physics = tree.nodes().iter().find(|n| n.path == path(&["form=article", "kind=wikipedia", "topic=physics"])).unwrap();
    assert_eq!((physics.own_shards(), physics.subtree()), (2..3, 2..5));
    assert_eq!(physics.total.documents, 3 + 2 + 5);
    assert_eq!(tree.nodes().len(), 9, "root, two forms, three kinds, two topics and one subtopic");
}

#[test]
fn chunks_round_trip_and_refuse_any_other_encoding() {
    let (tree, _) = sample();
    let chunks = tree.encode().unwrap();
    assert_eq!(Tree::decode(chunks.iter().map(Vec::as_slice)).unwrap(), tree);
    let text = String::from_utf8(chunks.concat()).unwrap();
    let spaced = text.replacen("\"first\":", "\"first\": ", 1);
    assert!(Tree::decode([spaced.as_bytes()]).is_err(), "a record that is not canonical");
    assert!(Tree::decode([text.trim_end().as_bytes()]).is_err(), "a chunk that ends inside a line");
}

/// Re-validates the sample's records after `edit`.
fn edited(edit: impl FnOnce(&mut Vec<Node>)) -> Result<Tree, TreeError> {
    let mut nodes = sample().0.nodes().to_vec();
    edit(&mut nodes);
    Tree::from_nodes(nodes)
}

#[test]
fn validation_refuses_every_inconsistent_tree() {
    assert!(edited(|_| ()).is_ok());
    assert!(edited(|n| n.swap(1, 2)).is_err(), "records out of order");
    assert!(edited(|n| { n.remove(1); }).is_err(), "a node without its parent record");
    assert!(edited(|n| n[2].own.documents += 1).is_err(), "a total that is not the sum of its subtree");
    assert!(edited(|n| n[3].first += 1).is_err(), "a shard range that does not follow the previous one");
    assert!(edited(|n| n.push(Node { path: path(&["form=video"]), first: 6, own: Counts::default(), total: Counts::default() })).is_err(), "an empty node");
    assert!(edited(|n| { n.remove(0); }).is_err(), "no root");
    assert!(TreeBuilder::new().finish().is_err());
    assert!(TreeBuilder::new().place(Vec::new(), shard(1), 0, 0).is_err(), "a shard without documents");
}

#[test]
fn facets_refuse_names_and_values_the_syntax_cannot_carry() {
    for bad in ["Kind=x", "kind=", "kind=a,b", "kind=a=b", "=x", "kind= x", "kind=a\nb", "9kind=x"] {
        assert!(bad.parse::<Facet>().is_err(), "{bad:?}");
    }
    let f: Facet = "source_id=ab12 cd".parse().unwrap();
    assert_eq!((f.name(), f.value(), f.to_string().as_str()), ("source_id", "ab12 cd", "source_id=ab12 cd"));
}

#[test]
fn selections_take_subtrees_by_any_facet_on_the_path() {
    let (tree, _) = sample();
    let select = |c: &[&str]| Selection::parse(c).and_then(|s| s.nodes(&tree).map(|(nodes, sum)| (nodes.iter().map(|n| n.own_shards()).collect::<Vec<_>>(), sum.documents)));
    assert_eq!(select(&[]).unwrap().1, 21);
    assert_eq!(select(&["topic=physics"]).unwrap(), (vec![2..3, 3..5], 10), "physics and its subtopic");
    assert_eq!(select(&["kind=wikipedia,dolly", "form=article"]).unwrap().1, 4 + 6 + 3 + 2 + 5);
    assert_eq!(select(&["kind=dolly", "kind=oasst2"]).unwrap(), (vec![0..1, 5..6], 5), "repeated names are alternatives");
    assert!(select(&["kind=web"]).is_err(), "a value the tree does not hold");
    assert!(select(&["form=dialogue", "topic=history"]).is_err(), "constraints that select nothing");
    let dialogue = Selection::parse(&["form=article,dialogue"]).unwrap().restrict("form", "dialogue").unwrap();
    assert_eq!(dialogue.nodes(&tree).unwrap().1.documents, 1);
    assert!(Selection::parse(&["form=article"]).unwrap().restrict("form", "dialogue").unwrap().nodes(&tree).is_err());
}

#[test]
fn selections_serialize_as_validated_maps() {
    let s = Selection::parse(&["kind=wikipedia", "form=article", "kind=dolly"]).unwrap();
    let json = serde_json::to_string(&s).unwrap();
    assert_eq!(json, r#"{"form":["article"],"kind":["dolly","wikipedia"]}"#);
    assert_eq!(serde_json::from_str::<Selection>(&json).unwrap(), s);
    assert!(serde_json::from_str::<Selection>(r#"{"kind":[]}"#).is_err());
    assert!(serde_json::from_str::<Selection>(r#"{"Kind":["x"]}"#).is_err());
    assert!(Selection::default().is_all() && !s.is_all());
}

#[test]
fn stored_trees_lead_the_leaves_and_bind_their_shards() {
    let dir = tempfile::tempdir().unwrap();
    let cas = crate::LocalCas::init(dir.path().join("cas"), crate::CasOptions::default()).unwrap();
    let (tree, shards) = sample();
    let chunks = store_chunks(&cas, &tree).unwrap();
    assert!(chunks.iter().all(|c| c.role == TREE_ROLE) && !chunks.is_empty());
    let leaves = |shards: &[ObjectRef]| chunks.iter().chain(shards).cloned().collect::<Vec<_>>();
    let (loaded, rest) = load_tree(&cas, leaves(&shards)).unwrap();
    assert_eq!((loaded, rest), (tree, shards.clone()));
    assert!(load_tree(&cas, leaves(&shards[1..])).is_err(), "a shard missing");
    let mut swapped = shards.clone();
    swapped.swap(0, 1);
    assert!(load_tree(&cas, leaves(&swapped)).is_err(), "shards out of tree order");
    assert!(load_tree(&cas, shards.clone()).is_err(), "no tree");
}
