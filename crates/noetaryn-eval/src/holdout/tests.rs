// SPDX-License-Identifier: Apache-2.0
//! The hold-out on generated pools: seeded, order-free selection, and the
//! check of training pools against it.

use std::collections::BTreeMap;

use noetaryn_store::{Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_text::{write_pool, Body, Document, Turn};

use super::*;

fn article(n: usize) -> Document {
    let text: Vec<String> = (0..60).map(|i| format!("w{n}x{i}")).collect();
    let body = Body::Article { text: text.join(" ") };
    Document { source_sha256: Digest::of(b"wiki"), key: format!("a{n}"), content_sha256: body.digest(), body }
}

fn dialogue(n: usize) -> Document {
    let turn = |role: &str, text: String| Turn { role: role.into(), text };
    let body = Body::Dialogue { turns: vec![turn("user", format!("Question {n} about the sea?")), turn("assistant", format!("Answer {n} is water."))] };
    Document { source_sha256: Digest::of(b"oasst"), key: format!("d{n}"), content_sha256: body.digest(), body }
}

/// A pool of `docs` in shards of three, its kind and split recorded.
fn pool(cas: &LocalCas, docs: &[Document], split: &str, parents: Vec<Digest>) -> Digest {
    pool_with(cas, docs, split, parents, &[])
}

/// A pool with further manifest attributes.
fn pool_with(cas: &LocalCas, docs: &[Document], split: &str, parents: Vec<Digest>, extra: &[(&str, &str)]) -> Digest {
    let mut attributes = BTreeMap::from([("encoding".to_string(), "utf8-jsonl".to_string()), ("split".to_string(), split.to_string())]);
    attributes.extend(extra.iter().map(|&(k, v)| (k.to_string(), v.to_string())));
    let mut tree = SegmentedBuilder::new(ManifestKind::Dataset, parents, attributes).unwrap().with_max_entries(4);
    let mut put = |m: EncodedManifest| -> noetaryn_text::Result<()> {
        cas.put_bytes(&m.bytes)?;
        Ok(())
    };
    for chunk in docs.chunks(3) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|d| [serde_json::to_vec(d).unwrap(), b"\n".to_vec()].concat()).collect();
        let r = cas.put_bytes(&bytes).unwrap();
        tree.push(ObjectRef { role: "articles".into(), sha256: r.digest, bytes: r.bytes }, &mut put).unwrap();
    }
    cas.put_bytes(&tree.finish(&mut put).unwrap().bytes).unwrap().digest
}

fn stream(cas: &LocalCas, root: Digest) -> Vec<u8> {
    let mut out = Vec::new();
    write_pool(cas, &root, &mut out).unwrap();
    out
}

fn corpus() -> Vec<Document> {
    (0..40).map(article).chain((0..20).map(dialogue)).collect()
}

const HALF: Rates = Rates { articles_per_million: 500_000, dialogues_per_million: 500_000 };

#[test]
fn draw_is_seeded_and_independent_of_order() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), Default::default()).unwrap();
    let docs = corpus();
    let root = pool(&cas, &docs, "unsplit", vec![]);
    let (held, summary) = draw(stream(&cas, root).as_slice(), 7, HALF).unwrap();
    assert_eq!((summary.pool_sha256, summary.stream.articles, summary.stream.dialogues), (root, 40, 20));
    assert_eq!(summary.held_out_articles + summary.held_out_dialogues, held.len() as u64);
    assert!(held.len() > 15 && held.len() < 45, "about half: {}", held.len());
    assert_eq!(summary.identities_sha256, Digest::of(identities(&held).as_bytes()));
    let listed = identities(&held);
    let lines: Vec<&str> = listed.lines().collect();
    assert!(lines.windows(2).all(|w| w[0] < w[1]), "sorted and distinct");

    let reversed: Vec<Document> = docs.iter().rev().cloned().collect();
    let other = pool(&cas, &reversed, "unsplit", vec![]);
    let (again, _) = draw(stream(&cas, other).as_slice(), 7, HALF).unwrap();
    assert_eq!(identities(&again), identities(&held), "the order of the pool does not matter");
    assert_ne!(identities(&draw(stream(&cas, root).as_slice(), 8, HALF).unwrap().0), identities(&held));

    let all = Rates { articles_per_million: 1_000_000, dialogues_per_million: 1_000_000 };
    assert_eq!(draw(stream(&cas, root).as_slice(), 7, all).unwrap().0, docs);
    let none = Rates { articles_per_million: 0, dialogues_per_million: 0 };
    assert!(draw(stream(&cas, root).as_slice(), 7, none).is_err(), "an empty hold-out");
    let only_dialogues = Rates { articles_per_million: 0, dialogues_per_million: 1_000_000 };
    assert!(draw(stream(&cas, root).as_slice(), 7, only_dialogues).unwrap().0.iter().all(|d| d.body.is_dialogue()));
    let train = pool(&cas, &docs, "train", vec![root]);
    assert!(draw(stream(&cas, train).as_slice(), 7, HALF).is_err(), "only an unsplit pool is drawn from");
}

#[test]
fn check_finds_held_documents_and_their_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), Default::default()).unwrap();
    let docs = corpus();
    let root = pool(&cas, &docs, "unsplit", vec![]);
    let (held, _) = draw(stream(&cas, root).as_slice(), 3, HALF).unwrap();
    let ids = identities(&held);
    let rest: Vec<Document> = docs.iter().filter(|d| !ids.contains(&format!("{}\n", d.id()))).cloned().collect();
    let run = |train: &[Document], parents: Vec<Digest>, split: &str| check(stream(&cas, pool(&cas, train, split, parents)).as_slice(), &root, &held, 4, dir.path());

    let clean = run(&rest, vec![root], "train").unwrap();
    assert!(clean.excluded && clean.violations.is_empty());
    assert_eq!(clean.stream.articles + clean.stream.dialogues, rest.len() as u64);

    let source = held.iter().find(|d| !d.body.is_dialogue()).unwrap().clone();
    let mut exact = source.clone();
    exact.key = "copy".into();
    let Body::Article { text } = &source.body else { unreachable!("an article") };
    let near_body = Body::Article { text: text.split_once(' ').unwrap().1.to_owned() };
    let near = Document { key: "near".into(), content_sha256: near_body.digest(), body: near_body, ..source.clone() };
    let tainted: Vec<Document> = rest.iter().cloned().chain([source.clone(), exact, near]).collect();
    let found = run(&tainted, vec![root], "train").unwrap();
    assert!(!found.excluded);
    assert_eq!(found.violations, BTreeMap::from([("exact", 1), ("identity", 1), ("near", 1)]));
    assert_eq!(found.examples["identity"], vec![source.id()]);

    assert!(run(&rest, vec![], "train").is_err(), "not derived from the held-out pool");
    // A pool of other parents inherits the hold-out only with its identities.
    let digest = Digest::of(ids.as_bytes()).to_hex();
    let inherit = |train: &[Document], digest: &str, flag: &str| {
        let attrs = [("held_out_inherited", flag), ("held_out_identities_sha256", digest)];
        check(stream(&cas, pool_with(&cas, train, "train", vec![], &attrs)).as_slice(), &root, &held, 4, dir.path())
    };
    assert!(inherit(&rest, &digest, "true").unwrap().excluded);
    assert_eq!(inherit(&tainted, &digest, "true").unwrap().violations.len(), 3, "the content is checked in full");
    assert!(inherit(&rest, &Digest::of(b"other").to_hex(), "true").is_err(), "other identities");
    assert!(inherit(&rest, &digest, "false").is_err(), "not marked inherited");
    assert!(run(&rest, vec![root], "unsplit").is_err(), "not a training pool");
}
