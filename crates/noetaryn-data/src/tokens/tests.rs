// SPDX-License-Identifier: Apache-2.0
//! Shelving of token shards into the knowledge tree: full shards are cut at
//! their size, open shards stay within their shared budget, and the same
//! documents always give the same shards.

use noetaryn_store::formats::tokenshard::TokenShard;
use noetaryn_store::formats::tree::{Facet, Tree};
use noetaryn_store::{CasOptions, Digest, LocalCas, ObjectRef, ObjectStore};

use super::place::Shelves;

fn path(form: &str, kind: &str) -> Vec<Facet> {
    vec![Facet::new("form", form).unwrap(), Facet::new("kind", kind).unwrap()]
}

/// Shelves `docs` with shards of `shard_tokens` tokens and a budget of
/// `buffer_bytes`, and returns the tree and its shards.
fn shelve(cas: &LocalCas, docs: &[(Vec<Facet>, Vec<u32>)], shard_tokens: u64, buffer_bytes: u64) -> (Tree, Vec<ObjectRef>) {
    let mut shelves = Shelves::new(cas, Digest::of(b"tokenizer"), 100, shard_tokens, buffer_bytes);
    for (p, ids) in docs {
        shelves.push(p.clone(), ids).unwrap();
    }
    shelves.finish().unwrap()
}

fn documents(cas: &LocalCas, shard: &ObjectRef) -> Vec<Vec<u32>> {
    let bytes = cas.read_small(&shard.sha256, shard.bytes).unwrap();
    let s = TokenShard::parse(&bytes).unwrap();
    (0..s.document_count).map(|d| s.document(d)).collect()
}

fn own_shards(tree: &Tree, p: &[Facet]) -> u64 {
    tree.nodes().iter().find(|n| n.path == p).map_or(0, |n| n.own.shards)
}

#[test]
fn a_full_shard_is_written_and_the_next_document_opens_another() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let wiki = path("article", "wiki");
    let docs: Vec<_> = [vec![1, 2], vec![3, 4], vec![5, 6]].into_iter().map(|ids| (wiki.clone(), ids)).collect();
    let (tree, shards) = shelve(&cas, &docs, 4, 1 << 20);
    assert_eq!(own_shards(&tree, &wiki), 2);
    assert_eq!(documents(&cas, &shards[0]), [vec![1, 2], vec![3, 4]]);
    assert_eq!(documents(&cas, &shards[1]), [vec![5, 6]]);
    assert_eq!((tree.root().total.documents, tree.root().total.tokens), (3, 6));
    assert!(shards.iter().all(|s| s.role == "articles"));
}

#[test]
fn past_the_budget_the_largest_open_shard_is_written_early() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let (web, chat) = (path("article", "web"), path("dialogue", "oasst2"));
    // Two-byte tokens and a budget of five: the third push holds six and
    // writes the larger shard, web's four tokens, while chat's two stay open.
    let docs = vec![(web.clone(), vec![1, 2, 3, 4]), (chat.clone(), vec![5]), (chat.clone(), vec![6]), (web.clone(), vec![7]), (chat.clone(), vec![8])];
    let (tree, shards) = shelve(&cas, &docs, 1 << 20, 10);
    assert_eq!((own_shards(&tree, &web), own_shards(&tree, &chat)), (2, 1));
    let by_form: Vec<(&str, Vec<Vec<u32>>)> = shards.iter().map(|s| (s.role.as_str(), documents(&cas, s))).collect();
    assert!(by_form.contains(&("articles", vec![vec![1, 2, 3, 4]])));
    assert!(by_form.contains(&("articles", vec![vec![7]])));
    assert!(by_form.contains(&("dialogues", vec![vec![5], vec![6], vec![8]])));
    assert_eq!(shelve(&cas, &docs, 1 << 20, 10).1, shards, "the same documents give the same shards");
}
