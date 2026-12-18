// SPDX-License-Identifier: Apache-2.0
//! Generated checks of near-duplicate decisions, content identity and pool
//! streams.

use std::collections::{BTreeMap, HashSet};
use std::io::Cursor;

use noetaryn_store::{Digest, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};

use crate::*;

// The original exhaustive comparison is the oracle for the index's size
// pruning and cached query set. It deliberately counts every intersection.
fn similar(a: &str, b: &str) -> bool {
    let a: Vec<_> = a.split(' ').collect();
    let b: Vec<_> = b.split(' ').collect();
    let a: HashSet<_> = a.windows(5.min(a.len())).collect();
    let b: HashSet<_> = b.windows(5.min(b.len())).collect();
    let common = a.intersection(&b).count();
    100 * common >= 80 * (a.len() + b.len() - common)
}

#[test]
fn lsh_matches_exhaustive_greedy_decisions_on_generated_groups() {
    let scratch = tempfile::tempdir().unwrap();
    let mut index = Index::new(scratch.path()).unwrap();
    let mut retained: Vec<(Digest, String)> = Vec::new();
    let mut accepted = 0;
    let mut near = 0;
    let mut exact = 0;
    for group in 0..30 {
        let words: Vec<_> = (0..100).map(|i| format!("word{group}x{i}")).collect();
        let text = words.join(" ");
        for version in [text.clone(), text, words[1..].join(" "), words[..40].join(" ")] {
            let digest = Digest::of(version.as_bytes());
            let expected = retained.iter().find(|(_, s)| similar(s, &version)).map(|(id, _)| *id);
            let result = index.insert(Signature::new(digest, &version, false)).unwrap();
            assert_eq!(result.map(|(_, id)| id), expected, "group {group}");
            match result {
                None => {
                    retained.push((digest, version));
                    accepted += 1;
                }
                Some(("near", _)) => near += 1,
                Some(("exact", _)) => exact += 1,
                _ => panic!("unexpected decision"),
            }
        }
    }
    assert_eq!((accepted, near, exact), (60, 30, 30));
    assert!(index.scratch_bytes() < retained.iter().map(|(_, text)| text.len() as u64).sum::<u64>());
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    assert!(similar("a b c d e f g h", "a b c d e f g h i"));
    assert!(!similar("a b c d e f g h", "a b c d e f g h i j"));
}

#[test]
fn find_only_reads_the_index() {
    let words: Vec<_> = (0..60).map(|i| format!("term{i}")).collect();
    let (text, near) = (words.join(" "), words[1..].join(" "));
    let scratch = tempfile::tempdir().unwrap();
    let mut index = Index::new(scratch.path()).unwrap();
    let sig = |t: &str, dialogue| Signature::new(Digest::of(t.as_bytes()), t, dialogue);
    assert!(index.find(&sig(&text, false)).unwrap().is_none());
    assert!(index.find(&sig(&text, false)).unwrap().is_none(), "find retains nothing");
    assert!(index.insert(sig(&text, false)).unwrap().is_none());
    assert_eq!(index.find(&sig(&text, false)).unwrap().map(|f| f.0), Some("exact"));
    assert_eq!(index.find(&sig(&near, false)).unwrap().map(|f| f.0), Some("near"));
    assert!(index.find(&sig(&near, true)).unwrap().is_none(), "a dialogue never matches an article");
    assert_eq!(index.insert(sig(&near, false)).unwrap(), Some(("near", Digest::of(text.as_bytes()))));
    assert_eq!(index.find(&sig(&near, false)).unwrap(), Some(("exact", Digest::of(text.as_bytes()))));
}

#[test]
fn repeated_shingles_keep_exact_cardinality() {
    let scratch = tempfile::tempdir().unwrap();
    let mut index = Index::new(scratch.path()).unwrap();
    let short = "a b c d e f a b c d e f";
    let long = std::iter::repeat_n("a b c d e f", 100).collect::<Vec<_>>().join(" ");
    assert!(similar(short, &long));
    assert!(index.insert(Signature::new(Digest::of(short.as_bytes()), short, false)).unwrap().is_none());
    assert_eq!(index.insert(Signature::new(Digest::of(long.as_bytes()), &long, false)).unwrap(),
        Some(("near", Digest::of(short.as_bytes()))));
}

fn document(source: Digest, key: &str, body: Body) -> Document {
    Document { source_sha256: source, key: key.into(), content_sha256: body.digest(), body }
}

#[test]
fn documents_carry_their_content_identity() {
    let turns = |a: &str, b: &str| Body::Dialogue {
        turns: vec![Turn { role: "user".into(), text: a.into() }, Turn { role: "assistant".into(), text: b.into() }],
    };
    let d = document(Digest::of(b"src"), "7", turns("Why?", "Because."));
    assert_eq!(d.body.text(), "Why?\nBecause.");
    assert_ne!(d.body.digest(), turns("Why?\nBecause", ".").digest(), "turn boundaries are part of the identity");
    assert_eq!(d.id(), format!("{}/7", Digest::of(b"src")));
    let line = serde_json::to_vec(&d).unwrap();
    assert_eq!(Document::parse_shard(&[line.as_slice(), b"\n"].concat()).unwrap(), vec![d.clone()]);
    d.verify().unwrap();
    let mut altered = d;
    altered.body = turns("Why?", "Because!");
    assert!(altered.verify().is_err());
}

/// A pool of `shards` document shards, two documents each, in a segment
/// tree of two entries per manifest, plus one exclusion ledger.
fn pool(cas: &LocalCas, shards: usize) -> (Digest, Vec<Document>) {
    let attributes = BTreeMap::from([("split".to_string(), "unsplit".to_string())]);
    let mut tree = SegmentedBuilder::new(ManifestKind::Dataset, vec![], attributes).unwrap().with_max_entries(2);
    let mut put = |m: EncodedManifest| -> Result<()> {
        cas.put_bytes(&m.bytes)?;
        Ok(())
    };
    let mut docs = Vec::new();
    for s in 0..shards {
        let mut bytes = Vec::new();
        for k in 0..2 {
            let d = document(Digest::of(b"src"), &format!("{s}-{k}"), Body::Article { text: format!("Article {s} {k}.") });
            bytes.extend(serde_json::to_vec(&d).unwrap());
            bytes.push(b'\n');
            docs.push(d);
        }
        let r = cas.put_bytes(&bytes).unwrap();
        tree.push(ObjectRef { role: "articles".into(), sha256: r.digest, bytes: r.bytes }, &mut put).unwrap();
    }
    let ledger = cas.put_bytes(b"{}\n").unwrap();
    tree.push(ObjectRef { role: "exclusions".into(), sha256: ledger.digest, bytes: ledger.bytes }, &mut put).unwrap();
    (cas.put_bytes(&tree.finish(&mut put).unwrap().bytes).unwrap().digest, docs)
}

fn read(stream: &[u8]) -> Result<(Digest, Vec<Document>, StreamCounts)> {
    let reader = PoolReader::open(Cursor::new(stream))?;
    let root = reader.root;
    let mut docs = Vec::new();
    let counts = reader.shards(|shard| {
        docs.extend(shard);
        Ok(())
    })?;
    Ok((root, docs, counts))
}

#[test]
fn pool_streams_carry_exactly_the_tree() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), Default::default()).unwrap();
    let (root, docs) = pool(&cas, 5);
    let mut stream = Vec::new();
    let written = write_pool(&cas, &root, &mut stream).unwrap();
    let (read_root, read_docs, counts) = read(&stream).unwrap();
    assert_eq!((read_root, &read_docs), (root, &docs));
    assert_eq!(counts, written, "the writer counts what the reader reads");
    assert_eq!((counts.shards, counts.articles), (5, 10));
    assert!(written.manifests > 2, "the tree has segments");

    let text = String::from_utf8_lossy(&stream).into_owned();
    let first_shard = text.find("\nshard ").unwrap() + 1;
    let mut altered = stream.clone();
    let body = first_shard + text[first_shard..].find('\n').unwrap() + 20;
    altered[body] ^= 1;
    assert!(read(&altered).is_err(), "an altered shard");
    let next_shard = first_shard + 1 + text[first_shard + 1..].find("\nshard ").unwrap() + 1;
    let skipped = [&stream[..first_shard], &stream[next_shard..]].concat();
    assert!(read(&skipped).is_err(), "a shard left out");
    assert!(read(&[stream.as_slice(), b"x"].concat()).is_err(), "bytes after the end");
    assert!(read(&stream[..stream.len() - 4]).is_err(), "no end");
    let mut forged = stream.clone();
    forged[30] = if forged[30] == b'0' { b'1' } else { b'0' };
    assert!(read(&forged).is_err(), "another root");
}
