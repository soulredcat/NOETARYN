// SPDX-License-Identifier: Apache-2.0
use std::collections::BTreeMap;

use noetaryn_store::formats::tokenshard::TokenShardWriter;
use noetaryn_store::formats::tree::{store_chunks, Selection, TreeBuilder, TREE_FORMAT};
use noetaryn_store::{CasOptions, Digest, EncodedManifest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts};

use super::*;
use crate::evaluation::scoring::TokenDocs;
use crate::training::TokenStream;

fn texts() -> Vec<String> {
    (0..48).map(|i| format!("Document {i}: the river {} flows past {} old mills, and the miller's dog sleeps.", i * 7, i % 5)).collect()
}

fn put(cas: &LocalCas, bytes: &[u8]) -> ObjectRef {
    let r = cas.put_bytes(bytes).unwrap();
    ObjectRef { role: String::new(), sha256: r.digest, bytes: r.bytes }
}

fn tokenizer_manifest(cas: &LocalCas, bpe: &Bpe) -> Digest {
    let refs = vec![
        ObjectRef { role: "spec".into(), ..put(cas, &bpe.spec_bytes()) },
        ObjectRef { role: "merges".into(), ..put(cas, &bpe.merges_bytes()) },
    ];
    let attributes = BTreeMap::from([("tokenizer".to_string(), bpe.digest().to_hex())]);
    let encoded = Manifest::new(ManifestKind::Tokenizer, vec![], refs, attributes).unwrap().encode().unwrap();
    cas.put_bytes(&encoded.bytes).unwrap().digest
}

const ARTICLES: &[&str] = &["form=article", "kind=wikipedia"];

/// A token manifest of `format` naming `tokenizer`, whose tree places each
/// `(path, shard, documents, tokens)` in order; `edit` changes its attributes.
fn tree_manifest(cas: &LocalCas, parent: Digest, tokenizer: Digest, format: &str, placed: Vec<(&[&str], ObjectRef, u64, u64)>, edit: impl FnOnce(&mut BTreeMap<String, String>)) -> Digest {
    let mut builder = TreeBuilder::new();
    for (path, shard, documents, tokens) in placed {
        builder.place(path.iter().map(|f| f.parse().unwrap()).collect(), shard, documents, tokens).unwrap();
    }
    let (tree, shards) = builder.finish().unwrap();
    let chunks = store_chunks(cas, &tree).unwrap();
    let total = tree.root().total;
    let mut attributes = BTreeMap::from([
        ("format".to_string(), format.to_string()),
        ("tokenizer".into(), tokenizer.to_hex()),
        ("documents".into(), total.documents.to_string()),
        ("tokens".into(), total.tokens.to_string()),
        ("tree.format".into(), TREE_FORMAT.into()),
        ("tree.nodes".into(), tree.nodes().len().to_string()),
        ("tree.depth".into(), tree.depth().to_string()),
    ]);
    edit(&mut attributes);
    let mut segments = SegmentedBuilder::new(ManifestKind::Tokens, vec![parent], attributes).unwrap();
    let mut sink = |doc: EncodedManifest| -> Result<(), Box<dyn std::error::Error>> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for r in chunks.iter().chain(&shards) {
        segments.push(r.clone(), &mut sink).unwrap();
    }
    cas.put_bytes(&segments.finish(&mut sink).unwrap().bytes).unwrap().digest
}

/// A shard of `docs` written for tokenizer `identity`.
fn shard(cas: &LocalCas, identity: Digest, vocab: u32, role: &str, docs: &[Vec<u32>]) -> (ObjectRef, u64, u64) {
    let mut w = TokenShardWriter::new(Vec::new(), identity, vocab).unwrap();
    docs.iter().for_each(|d| w.push_document(d).unwrap());
    let tokens = docs.iter().map(|d| d.len() as u64).sum();
    (ObjectRef { role: role.into(), ..put(cas, &w.finish().unwrap()) }, docs.len() as u64, tokens)
}

/// Token shards of `docs` (three documents each), written for tokenizer
/// `identity` and placed at one path, under a token manifest that names
/// `attribute` as its tokenizer.
fn tokens_manifest(cas: &LocalCas, parent: Digest, (identity, attribute): (Digest, Digest), vocab: u32, format: &str, docs: &[Vec<u32>]) -> (Digest, Vec<Digest>) {
    let placed: Vec<_> = docs.chunks(3).map(|chunk| {
        let (r, documents, tokens) = shard(cas, identity, vocab, "articles", chunk);
        (ARTICLES, r, documents, tokens)
    }).collect();
    let digests = placed.iter().map(|p| p.1.sha256).collect();
    (tree_manifest(cas, parent, attribute, format, placed, |_| ()), digests)
}

#[test]
fn a_token_manifest_becomes_a_training_stream_and_a_validation_split() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let texts = texts();
    let mut counts = ChunkCounts::default();
    texts.iter().for_each(|t| counts.add(t));
    let bpe = fit(&counts, 300).unwrap();
    let mut enc = bpe.encoder();
    let docs: Vec<Vec<u32>> = texts.iter().map(|t| enc.document(t)).collect();
    let parent = tokenizer_manifest(&cas, &bpe);
    let (root, shards) = tokens_manifest(&cas, parent, (bpe.digest(), bpe.digest()), bpe.vocab_size(), TOKENS_FORMAT, &docs);

    let got = load(&cas, &root, &Selection::default(), 250_000, 11, 2).unwrap();
    assert_eq!(got.tokenizer.digest(), bpe.digest());
    let (mut train, mut valid, mut bytes) = (Vec::new(), Vec::new(), 0);
    for (i, (doc, text)) in docs.iter().zip(&texts).enumerate() {
        if held_out(&shards[i / 3], (i % 3) as u64, 250_000) {
            valid.push(doc.clone());
            bytes += text.len() as u64;
        } else {
            train.push(doc.clone());
        }
    }
    assert!(!valid.is_empty() && !train.is_empty(), "the split holds both sides");
    assert_eq!(tokenizer_of(&cas, &bpe.digest()).unwrap().digest(), bpe.digest(), "the identity names the specification object");
    assert!(tokenizer_of(&cas, &Digest::of(b"absent")).is_err());
    assert_eq!(got.valid, TokenDocs { docs: valid, bytes });
    assert_eq!(got.train_documents, train.len());
    let want = TokenStream::pack(train, 11);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    got.train.window(0, got.train.len(), &mut a);
    want.window(0, want.len(), &mut b);
    assert_eq!(a, b, "the stream is the training documents in the order of the seed");

    assert_eq!(load(&cas, &root, &Selection::default(), 0, 11, 2).unwrap().valid.docs.len(), 0);
    assert_eq!(load(&cas, &root, &Selection::default(), 1_000_000, 11, 2).unwrap().train_documents, 0);
    assert!(load(&cas, &root, &Selection::default(), 1_000_001, 11, 2).is_err());
}

#[test]
fn foreign_manifests_and_shards_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let mut counts = ChunkCounts::default();
    texts().iter().for_each(|t| counts.add(t));
    let bpe = fit(&counts, 280).unwrap();
    let parent = tokenizer_manifest(&cas, &bpe);
    let docs = vec![vec![256, 104, 105]; 4];
    let (ours, foreign) = (bpe.digest(), Digest::of(b"another tokenizer"));
    let (accepted, _) = tokens_manifest(&cas, parent, (ours, ours), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert_eq!(load(&cas, &accepted, &Selection::default(), 0, 1, 2).unwrap().train_documents, 4);
    let (other_format, _) = tokens_manifest(&cas, parent, (ours, ours), bpe.vocab_size(), "noetaryn.b1.tokens/0", &docs);
    assert!(load(&cas, &other_format, &Selection::default(), 0, 1, 2).is_err(), "unknown format");
    let (named_other, _) = tokens_manifest(&cas, parent, (ours, foreign), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &named_other, &Selection::default(), 0, 1, 2).is_err(), "manifest names another tokenizer");
    let (written_other, _) = tokens_manifest(&cas, parent, (foreign, ours), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &written_other, &Selection::default(), 0, 1, 2).is_err(), "shards of another tokenizer");
    let (no_tokenizer, _) = tokens_manifest(&cas, accepted, (ours, ours), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &no_tokenizer, &Selection::default(), 0, 1, 2).is_err(), "no tokenizer parent");
    assert!(load(&cas, &Digest::of(b"absent"), &Selection::default(), 0, 1, 2).is_err(), "absent manifest");
}

#[test]
fn assistant_windows_cover_answers_without_user_or_role_targets() {
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let doc = vec![BOS, USER, 1, 2, END_OF_TURN, ASSISTANT, 3, 4, 5, 6, 7, 8,
        END_OF_TURN, USER, 9, END_OF_TURN, ASSISTANT, 10, END_OF_TURN];
    let wanted = [3, 4, 5, 6, 7, 8, END_OF_TURN, 10, END_OF_TURN];
    for ctx in [1, 4, 8, 64] {
        let windows = assistant_windows(&doc, ctx).unwrap();
        let mut actual = Vec::new();
        for w in windows {
            assert!(w.end - w.start <= ctx + 1 && w.score_from > 0);
            actual.extend_from_slice(&doc[w.start + w.score_from..w.end]);
        }
        assert_eq!(actual, wanted);
    }
    assert!(assistant_ranges(&[BOS, USER, 1, ASSISTANT, 2, END_OF_TURN]).is_err());
    assert!(assistant_ranges(&[BOS, ASSISTANT, 1, END_OF_TURN]).is_err());
    assert!(assistant_ranges(&[BOS, USER, 1, END_OF_TURN]).unwrap().is_empty());
}

#[test]
fn dialogue_loading_keeps_the_split_and_counts_only_assistant_bytes() {
    use noetaryn_tokenizer::bpe::Role;
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let mut counts = ChunkCounts::default();
    counts.add("The answer is a test of a conversation.");
    let bpe = fit(&counts, 280).unwrap();
    let mut enc = bpe.encoder();
    let parent = tokenizer_manifest(&cas, &bpe);
    let mut article = TokenShardWriter::new(Vec::new(), bpe.digest(), bpe.vocab_size()).unwrap();
    article.push_document(&enc.document("An article must be ignored.")).unwrap();
    let mut dialogue = TokenShardWriter::new(Vec::new(), bpe.digest(), bpe.vocab_size()).unwrap();
    let answers: Vec<_> = (0..48).map(|i| format!("An answer number {i}.")).collect();
    for answer in &answers {
        dialogue.push_document(&enc.dialogue([(Role::User, "A user prompt."), (Role::Assistant, answer.as_str())])).unwrap();
    }
    let shard = put(&cas, &dialogue.finish().unwrap());
    let shard = ObjectRef { role: "dialogues".into(), ..shard };
    let article = ObjectRef { role: "articles".into(), ..put(&cas, &article.finish().unwrap()) };
    let dialogue_tokens = enc.dialogue([(Role::User, "A user prompt."), (Role::Assistant, answers[0].as_str())]).len() as u64;
    let answer_tokens: u64 = answers.iter().map(|a| enc.dialogue([(Role::User, "A user prompt."), (Role::Assistant, a.as_str())]).len() as u64).sum();
    assert!(answer_tokens >= dialogue_tokens);
    let article_tokens = enc.document("An article must be ignored.").len() as u64;
    let digest = tree_manifest(&cas, parent, bpe.digest(), TOKENS_FORMAT, vec![
        (ARTICLES, article, 1, article_tokens),
        (&["form=dialogue", "kind=oasst2"], shard.clone(), answers.len() as u64, answer_tokens),
    ], |_| ());
    let loaded = load_dialogue(&cas, &digest, &Selection::default(), 500_000, 4, 2).unwrap();
    let valid: Vec<_> = answers.iter().enumerate().filter(|(i, _)| held_out(&shard.sha256, *i as u64, 500_000)).collect();
    assert_eq!(loaded.valid.docs.len(), valid.len());
    assert_eq!(loaded.valid.bytes, valid.iter().map(|(_, answer)| answer.len() as u64).sum::<u64>());
    assert_eq!(loaded.train_documents + valid.len(), answers.len());
    assert!(load_dialogue(&cas, &digest, &Selection::default(), 0, 4, 2).is_err());
    let articles = Selection::parse(&["kind=wikipedia"]).unwrap();
    assert!(load_dialogue(&cas, &digest, &articles, 500_000, 4, 2).is_err(), "a selection without dialogues");
}

#[test]
fn only_selected_branches_are_read_and_checked_against_their_tree() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let mut counts = ChunkCounts::default();
    texts().iter().for_each(|t| counts.add(t));
    let bpe = fit(&counts, 280).unwrap();
    let (id, vocab) = (bpe.digest(), bpe.vocab_size());
    let parent = tokenizer_manifest(&cas, &bpe);
    let (wiki, d1, t1) = shard(&cas, id, vocab, "articles", &[vec![256, 104], vec![105]]);
    let (dolly, d2, t2) = shard(&cas, id, vocab, "articles", &[vec![104, 105, 106]]);
    // A branch whose shard is not in the store: reading it would fail.
    let absent = ObjectRef { role: "articles".into(), sha256: Digest::of(b"never stored"), bytes: 4096 };
    let placed = || vec![
        (&["form=article", "kind=wikipedia", "topic=physics"][..], wiki.clone(), d1, t1),
        (&["form=article", "kind=dolly"][..], dolly.clone(), d2, t2),
        (&["form=article", "kind=web"][..], absent.clone(), 7, 70),
    ];
    let root = tree_manifest(&cas, parent, id, TOKENS_FORMAT, placed(), |_| ());
    let take = |c: &[&str]| load(&cas, &root, &Selection::parse(c).unwrap(), 0, 1, 2);
    let physics = take(&["topic=physics"]).unwrap();
    assert_eq!((physics.train_documents, physics.branches.selected.documents, physics.branches.depth), (2, 2, 3));
    assert_eq!(take(&["kind=wikipedia,dolly"]).unwrap().train_documents, 3);
    assert!(take(&[]).is_err(), "the whole tree reads the absent shard");
    assert!(take(&["kind=news"]).is_err(), "a facet the tree does not hold");
    let lying = tree_manifest(&cas, parent, id, TOKENS_FORMAT, vec![(ARTICLES, wiki.clone(), d1 + 1, t1)], |_| ());
    assert!(load(&cas, &lying, &Selection::default(), 0, 1, 2).is_err(), "a tree that miscounts its shard's documents");
    let renamed = tree_manifest(&cas, parent, id, TOKENS_FORMAT, placed(), |a| { a.insert("tree.nodes".into(), "1".into()); });
    assert!(take(&["kind=dolly"]).is_ok() && load(&cas, &renamed, &Selection::parse(&["kind=dolly"]).unwrap(), 0, 1, 2).is_err(), "attributes that disagree with the tree");
}

#[test]
fn branches_are_cut_at_the_named_facets_with_the_same_split() {
    let dir = tempfile::tempdir().unwrap();
    let cas = LocalCas::init(dir.path().join("cas"), CasOptions::default()).unwrap();
    let mut counts = ChunkCounts::default();
    texts().iter().for_each(|t| counts.add(t));
    let bpe = fit(&counts, 280).unwrap();
    let (id, vocab) = (bpe.digest(), bpe.vocab_size());
    let parent = tokenizer_manifest(&cas, &bpe);
    let docs: Vec<Vec<u32>> = texts().iter().map(|t| bpe.encoder().document(t)).collect();
    let (quantum, d1, t1) = shard(&cas, id, vocab, "articles", &docs[..16]);
    let (optics, d2, t2) = shard(&cas, id, vocab, "articles", &docs[16..24]);
    let (organic, d3, t3) = shard(&cas, id, vocab, "articles", &docs[24..40]);
    let (unplaced, d4, t4) = shard(&cas, id, vocab, "articles", &docs[40..]);
    let placed = vec![
        (&["form=article", "subject=physics", "subject=quantum_physics", "tier=top"][..], quantum, d1, t1),
        (&["form=article", "subject=physics", "subject=optics", "tier=high"][..], optics, d2, t2),
        (&["form=article", "subject=chemistry", "tier=top"][..], organic, d3, t3),
        (&["form=article", "subject=unplaced", "tier=top"][..], unplaced, d4, t4),
    ];
    let root = tree_manifest(&cas, parent, id, TOKENS_FORMAT, placed, |_| ());
    let all = Selection::default();
    let cut = |by: &[&str]| -> Vec<(String, usize, usize)> {
        let by: Vec<String> = by.iter().map(|s| s.to_string()).collect();
        let b = load_branches(&cas, &root, &all, &by, 250_000, 3, 2).unwrap();
        b.branches.iter().map(|b| (b.name.clone(), b.documents, b.valid.docs.len())).collect()
    };
    let fields = cut(&["subject"]);
    let names: Vec<&str> = fields.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, ["subject=chemistry", "subject=physics", "subject=unplaced"]);
    let whole = load(&cas, &root, &all, 250_000, 3, 2).unwrap();
    assert_eq!(fields.iter().map(|(_, d, v)| d + v).sum::<usize>(), 48);
    assert_eq!((fields.iter().map(|(_, d, _)| d).sum::<usize>(), fields.iter().map(|(_, _, v)| v).sum::<usize>()), (whole.train_documents, whole.valid.docs.len()), "the split of one stream");
    let subfields = cut(&["subject", "subject"]);
    let names: Vec<&str> = subfields.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, ["subject=chemistry,subject=(none)", "subject=physics,subject=optics", "subject=physics,subject=quantum_physics", "subject=unplaced,subject=(none)"]);
    let by_tier = cut(&["tier", "subject"]);
    assert_eq!(by_tier[0].0, "tier=high,subject=physics");
    assert_eq!(by_tier.iter().map(|(_, d, v)| d + v).collect::<Vec<_>>(), [8, 16, 16, 8]);
}
