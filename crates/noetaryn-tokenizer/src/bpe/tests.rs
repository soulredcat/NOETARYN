// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use super::model::{FIRST_MERGE, MAX_VOCAB};
use super::split::{chunks, MAX_CHUNK_BYTES};
use super::*;

const TEXT: &str = "The cats near the river sleep. The cat near the rivers sleeps! \
    Don't the cats sleep? 1234 + 5678 = 6912.\n\n  The river's cats, the river's dogs.";

fn split(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    chunks(text, |c| out.push(c.to_owned()));
    out
}

fn sample(texts: &[&str]) -> ChunkCounts {
    let mut c = ChunkCounts::default();
    for t in texts {
        c.add(t);
    }
    c
}

/// Fitting by recounting every pair at every step: the definition the
/// incremental fit must reproduce.
fn naive_fit(texts: &[&str], vocab: u32) -> Vec<(u32, u32)> {
    let mut words: HashMap<Vec<u32>, i64> = HashMap::new();
    for t in texts {
        for c in split(t) {
            *words.entry(c.bytes().map(u32::from).collect()).or_default() += 1;
        }
    }
    let mut merges = Vec::new();
    while FIRST_MERGE + (merges.len() as u32) < vocab {
        let mut counts: HashMap<(u32, u32), i64> = HashMap::new();
        for (w, n) in &words {
            for p in w.windows(2) {
                *counts.entry((p[0], p[1])).or_default() += n;
            }
        }
        let Some((&pair, &n)) = counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) else { break };
        if n < 2 {
            break;
        }
        let id = FIRST_MERGE + merges.len() as u32;
        merges.push(pair);
        words = words.into_iter().map(|(w, n)| (apply(&w, pair, id), n)).fold(HashMap::new(), |mut m, (w, n)| {
            *m.entry(w).or_default() += n;
            m
        });
    }
    merges
}

fn apply(w: &[u32], pair: (u32, u32), id: u32) -> Vec<u32> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i < w.len() {
        if i + 1 < w.len() && (w[i], w[i + 1]) == pair {
            out.push(id);
            i += 2;
        } else {
            out.push(w[i]);
            i += 1;
        }
    }
    out
}

#[test]
fn split_rule_is_lossless_and_as_documented() {
    let text = "Hello, world! I don't 42x  ok\n\n  end";
    assert_eq!(
        split(text),
        ["Hello", ",", " world", "!", " I", " don", "'t", " ", "4", "2", "x", " ", " ok", "\n\n ", " end"]
    );
    for t in [TEXT, "", " ", "  \t\n", "a", "\u{e9}t\u{e9} \u{2019}tis", "x\u{20ac}\u{20ac}y 9\u{0663}"] {
        assert_eq!(split(t).concat(), t);
    }
    let long = "\u{20ac}".repeat(100);
    let parts = split(&long);
    assert_eq!(parts.iter().map(String::len).collect::<Vec<_>>(), [255, 45]);
    assert!(split(&"a".repeat(600)).iter().all(|c| c.len() <= MAX_CHUNK_BYTES));
}

#[test]
fn fit_matches_the_definition_and_ignores_count_order() {
    let texts = [TEXT, "the the the cat cat river", "sleep sleeps slept"];
    let reference = naive_fit(&texts, 340);
    let bpe = fit(&sample(&texts), 340).unwrap();
    assert_eq!(bpe.merges_bytes(), Bpe::new(reference).unwrap().merges_bytes());
    let mut parts = sample(&texts[..1]);
    parts.absorb(sample(&texts[1..]));
    assert_eq!(parts, sample(&texts));
    assert_eq!(fit(&parts, 340).unwrap().digest(), bpe.digest());
    assert_eq!(parts.bytes(), texts.iter().map(|t| t.len() as u64).sum::<u64>());
    assert!(parts.distinct() > 10);
    assert!(fit(&parts, FIRST_MERGE - 1).is_err() && fit(&parts, MAX_VOCAB + 1).is_err());
    // Small samples stop when no pair repeats.
    assert_eq!(fit(&sample(&["ab"]), 1000).unwrap().vocab_size(), FIRST_MERGE);
}

#[test]
fn encoding_applies_merges_in_fitted_order_and_round_trips() {
    let bpe = fit(&sample(&[TEXT]), 400).unwrap();
    let merges: Vec<(u32, u32)> = (0..bpe.vocab_size() - FIRST_MERGE).map(|r| bpe.merged(r)).collect();
    let mut enc = bpe.encoder();
    for text in [TEXT, "the riverside cats; unseen words \u{1F600} and 99 bottles", ""] {
        let mut tokens = Vec::new();
        enc.text(text, &mut tokens);
        let mut reference = Vec::new();
        for c in split(text) {
            let mut w: Vec<u32> = c.bytes().map(u32::from).collect();
            for (r, &pair) in merges.iter().enumerate() {
                w = apply(&w, pair, FIRST_MERGE + r as u32);
            }
            reference.extend(w);
        }
        assert_eq!(tokens, reference);
        assert_eq!(bpe.decode(&tokens).unwrap(), text.as_bytes());
        let doc = enc.document(text);
        assert_eq!((doc[0], &doc[1..]), (BOS, tokens.as_slice()));
    }
    let mut sample_tokens = Vec::new();
    enc.text(TEXT, &mut sample_tokens);
    assert!(sample_tokens.len() * 2 < TEXT.len(), "merges compress the fitted text");
}

#[test]
fn dialogues_mark_roles_and_turn_ends() {
    let bpe = fit(&sample(&[TEXT]), 300).unwrap();
    let mut enc = bpe.encoder();
    let tokens = enc.dialogue([(Role::User, "Why?"), (Role::Assistant, "Because.")]);
    assert_eq!(tokens[..2], [BOS, USER]);
    assert_eq!(tokens.iter().filter(|&&t| t == END_OF_TURN).count(), 2);
    assert!(tokens.contains(&ASSISTANT));
    assert_eq!(bpe.decode(&tokens).unwrap(), b"Why?Because.");
    assert!(bpe.decode(&[bpe.vocab_size()]).is_err());
    assert_eq!(Role::parse("assistant").unwrap(), Role::Assistant);
    assert!(Role::parse("system").is_err());
}

#[test]
fn stored_form_is_verified_and_pinned() {
    let bpe = fit(&sample(&[TEXT, "the the cats"]), 270).unwrap();
    let (spec, merges) = (bpe.spec_bytes(), bpe.merges_bytes());
    let loaded = Bpe::load(&spec, &merges).unwrap();
    assert_eq!(loaded.digest(), bpe.digest());
    assert_eq!(loaded.vocab_size(), 270);
    assert_eq!(bpe.digest().to_hex(), "9dd6cc958d08bb99984af584023423aabb62f1b000a2de9cd31c095940849b51", "format pinned");
    let mut tampered = merges.clone();
    tampered[12] ^= 1;
    assert!(Bpe::load(&spec, &tampered).is_err());
    assert!(Bpe::load(&spec, &merges[..merges.len() - 1]).is_err());
    let pretty = serde_json::to_vec_pretty(&serde_json::from_slice::<serde_json::Value>(&spec).unwrap()).unwrap();
    assert!(Bpe::load(&pretty, &merges).is_err(), "only the canonical form is accepted");
    assert!(Bpe::load(&crate::bytes::spec_bytes(), &merges).is_err());
    assert_ne!(bpe.digest(), crate::bytes::digest());
    let text = String::from_utf8(spec).unwrap();
    assert!(text.starts_with(r#"{"first_special":256,"format":"noetaryn.tokenizer","format_version":2,"kind":"byte-bpe""#), "{text}");
}

#[test]
fn merges_join_earlier_ordinary_tokens_once() {
    assert!(Bpe::new(vec![(97, 98)]).is_ok());
    assert!(Bpe::new(vec![(97, 98), (97, 98)]).is_err(), "duplicate");
    assert!(Bpe::new(vec![(97, FIRST_MERGE)]).is_err(), "not yet defined");
    assert!(Bpe::new(vec![(BOS, 97)]).is_err(), "special token");
    assert!(Bpe::new(vec![(97, 98); (MAX_VOCAB - FIRST_MERGE + 1) as usize]).is_err(), "too many");
}

#[test]
fn merge_expansion_cannot_exceed_a_pre_split_chunk() {
    let mut merges = Vec::new();
    let mut previous = u32::from(b'a');
    let mut bytes = 1;
    while bytes < MAX_CHUNK_BYTES {
        merges.push((previous, previous));
        previous = FIRST_MERGE + merges.len() as u32 - 1;
        bytes *= 2;
    }
    let bpe = Bpe::new(merges.clone()).unwrap();
    assert_eq!(bpe.max_token_bytes(), MAX_CHUNK_BYTES);
    merges.push((previous, previous));
    assert!(Bpe::new(merges).is_err());
}
