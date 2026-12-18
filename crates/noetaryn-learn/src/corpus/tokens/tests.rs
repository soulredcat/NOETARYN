// SPDX-License-Identifier: Apache-2.0
use std::collections::BTreeMap;

use noetaryn_store::formats::tokenshard::TokenShardWriter;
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

/// Token shards of `docs` (three documents each), written for tokenizer
/// `identity`, under a token manifest that names `attribute` as its tokenizer.
fn tokens_manifest(cas: &LocalCas, parent: Digest, (identity, attribute): (Digest, Digest), vocab: u32, format: &str, docs: &[Vec<u32>]) -> (Digest, Vec<Digest>) {
    let mut shards = Vec::new();
    for (i, chunk) in docs.chunks(3).enumerate() {
        let mut w = TokenShardWriter::new(Vec::new(), identity, vocab).unwrap();
        chunk.iter().for_each(|d| w.push_document(d).unwrap());
        shards.push(ObjectRef { role: format!("shard-{i:04}"), ..put(cas, &w.finish().unwrap()) });
    }
    let attributes = BTreeMap::from([("format".to_string(), format.to_string()), ("tokenizer".into(), attribute.to_hex())]);
    let mut tree = SegmentedBuilder::new(ManifestKind::Tokens, vec![parent], attributes).unwrap();
    let mut sink = |doc: EncodedManifest| -> Result<(), Box<dyn std::error::Error>> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for s in &shards {
        tree.push(s.clone(), &mut sink).unwrap();
    }
    (cas.put_bytes(&tree.finish(&mut sink).unwrap().bytes).unwrap().digest, shards.iter().map(|s| s.sha256).collect())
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

    let got = load(&cas, &root, 250_000, 11, 2).unwrap();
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

    assert_eq!(load(&cas, &root, 0, 11, 2).unwrap().valid.docs.len(), 0);
    assert_eq!(load(&cas, &root, 1_000_000, 11, 2).unwrap().train_documents, 0);
    assert!(load(&cas, &root, 1_000_001, 11, 2).is_err());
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
    assert_eq!(load(&cas, &accepted, 0, 1, 2).unwrap().train_documents, 4);
    let (other_format, _) = tokens_manifest(&cas, parent, (ours, ours), bpe.vocab_size(), "noetaryn.b1.tokens/0", &docs);
    assert!(load(&cas, &other_format, 0, 1, 2).is_err(), "unknown format");
    let (named_other, _) = tokens_manifest(&cas, parent, (ours, foreign), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &named_other, 0, 1, 2).is_err(), "manifest names another tokenizer");
    let (written_other, _) = tokens_manifest(&cas, parent, (foreign, ours), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &written_other, 0, 1, 2).is_err(), "shards of another tokenizer");
    let (no_tokenizer, _) = tokens_manifest(&cas, accepted, (ours, ours), bpe.vocab_size(), TOKENS_FORMAT, &docs);
    assert!(load(&cas, &no_tokenizer, 0, 1, 2).is_err(), "no tokenizer parent");
    assert!(load(&cas, &Digest::of(b"absent"), 0, 1, 2).is_err(), "absent manifest");
}
