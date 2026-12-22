// SPDX-License-Identifier: Apache-2.0
use std::borrow::Cow;
use std::io::Cursor;

use noetaryn_cognition::conversation::{inspect_record, Limits, RecordHeader, RecordTurn, Sampling, Stop};
use noetaryn_cognition::message::{CognitiveMessage, Representation, LANGUAGE_COMPONENT};
use noetaryn_cognition::retrieval::{LexicalQuery, EPISODIC_COMPONENT};
use noetaryn_cognition::working::WorkingContext;
use noetaryn_store::Digest;
use noetaryn_tokenizer::bpe::{fit, ChunkCounts, Role, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};

fn encoded(tokenizer: Digest, ids: &[u32]) -> CognitiveMessage<'_> {
    CognitiveMessage::new(LANGUAGE_COMPONENT, Representation::BpeTokens { tokenizer, ids: Cow::Borrowed(ids) }).unwrap()
}

#[test]
fn messages_round_trip_and_refuse_invalid_routes_and_versions() {
    let text = CognitiveMessage::new(LANGUAGE_COMPONENT, Representation::Text { text: Cow::Borrowed("source text") }).unwrap();
    let bytes = serde_json::to_vec(&text).unwrap();
    let restored: CognitiveMessage<'_> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(restored, text);
    assert_eq!(restored.route(LANGUAGE_COMPONENT).unwrap(), Representation::Text { text: Cow::Borrowed("source text") });
    assert!(text.clone().route("memory").is_err());
    assert!(CognitiveMessage::new("../language", Representation::Text { text: Cow::Borrowed("test") }).is_err());
    let mut json = serde_json::to_value(text).unwrap();
    json["format_version"] = 999.into();
    let encoded_json = serde_json::to_vec(&json).unwrap();
    let wrong: CognitiveMessage<'_> = serde_json::from_slice(&encoded_json).unwrap();
    assert!(wrong.route(LANGUAGE_COMPONENT).is_err());
    let tokens = encoded(Digest::of(b"tokenizer"), &[0, 1, 2]);
    let raw = serde_json::to_vec(&tokens).unwrap();
    let decoded: CognitiveMessage<'_> = serde_json::from_slice(&raw).unwrap();
    assert_eq!(decoded, tokens);
}

#[test]
fn working_context_reserves_boundaries_and_tracks_the_acknowledged_cache() {
    let tokenizer = Digest::of(b"tokenizer");
    let mut context = WorkingContext::new(tokenizer, 300, 14).unwrap();
    assert_eq!(context.pending(), &[BOS]);
    assert!(context.begin_turn(encoded(Digest::of(b"other"), &[1])).is_err());
    assert!(context.begin_turn(encoded(tokenizer, &[END_OF_TURN])).is_err());
    assert!(context.begin_turn(encoded(tokenizer, &[300])).is_err());
    assert_eq!(context.pending(), &[BOS]);
    context.begin_turn(encoded(tokenizer, &[11, 12])).unwrap();
    assert_eq!(context.pending(), &[BOS, USER, 11, 12, END_OF_TURN, ASSISTANT]);
    assert!(context.begin_turn(encoded(tokenizer, &[23])).is_err());
    context.mark_cached();
    assert_eq!(context.cached(), 6);
    assert!(context.pending().is_empty());
    context.push_reply(27).unwrap();
    assert_eq!(context.pending(), &[27]);
    context.mark_cached();
    context.finish_turn().unwrap();
    assert_eq!(context.pending(), &[END_OF_TURN]);
    // Five tokens for the next turn, plus one closing marker, exactly fit.
    context.begin_turn(encoded(tokenizer, &[31, 32])).unwrap();
    assert_eq!(context.pending(), &[END_OF_TURN, USER, 31, 32, END_OF_TURN, ASSISTANT]);
    assert_eq!(context.reply_room(), 0);
    assert!(context.push_reply(1).is_err());
    context.mark_cached();
    context.finish_turn().unwrap();
    assert_eq!(context.pending(), &[END_OF_TURN]);
    assert!(context.begin_turn(encoded(tokenizer, &[3])).is_err());
    assert!(context.finish_turn().is_err());
}

fn record() -> Vec<u8> {
    let header = RecordHeader::new(Digest::of(b"checkpoint"), Digest::of(b"tokenizer"), 2500, 100, 1024,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 42 }, Limits { max_new: 4, max_seconds: 10.0 }).unwrap();
    let user = RecordTurn::User { text: "private user text".into(), recorded_unix_ms: Some(101) };
    let assistant = RecordTurn::Assistant { text: "private reply".into(), recorded_unix_ms: Some(102), tokens: 2, stop: Stop::EndOfTurn, seconds: 0.1 };
    let mut data = serde_json::to_vec(&header).unwrap();
    for turn in [user, assistant] {
        data.push(b'\n');
        data.extend(serde_json::to_vec(&turn).unwrap());
    }
    data.push(b'\n');
    data
}

#[test]
fn historical_replay_preserves_role_framing_and_rejects_unverified_bytes() {
    let data = record();
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let expected = Digest::of(&data);
    let (context, summary) = WorkingContext::replay_record(&bpe, 128, expected, data.as_slice(), 4096).unwrap();
    let framed = bpe.encoder().dialogue([(Role::User, "private user text"), (Role::Assistant, "private reply")]);
    assert_eq!(context.pending(), framed);
    assert_eq!(context.cached(), 0);
    assert_eq!(summary.record_sha256, expected);
    assert!(WorkingContext::replay_record(&bpe, 128, Digest::of(b"different"), data.as_slice(), 4096).is_err());
    assert!(WorkingContext::replay_record(&bpe, framed.len() - 1, expected, data.as_slice(), 4096).is_err());
    let (limited, summary) = WorkingContext::replay_bounded(&bpe, 5, expected, data.as_slice(), 4096).unwrap();
    assert!(limited.is_none());
    assert_eq!(summary.record_sha256, expected);
    assert_eq!(summary.record_bytes, data.len() as u64);
    assert!(WorkingContext::replay_bounded(&bpe, 5, Digest::of(b"different"), data.as_slice(), 4096).is_err());
    // A complete user line without its assistant reply cannot become history.
    let end = data.iter().enumerate().filter_map(|(i, byte)| (*byte == b'\n').then_some(i)).nth(1).unwrap() + 1;
    assert!(WorkingContext::replay_record(&bpe, 128, Digest::of(&data[..end]), &data[..end], 4096).is_err());
}

#[test]
fn multiple_histories_share_one_bos_and_preserve_capacity_and_cache() {
    let data = record();
    let bpe = fit(&ChunkCounts::default(), FIRST_MERGE).unwrap();
    let expected = Digest::of(&data);
    let (history, _) = WorkingContext::replay_record(&bpe, 128, expected, data.as_slice(), 4096).unwrap();
    let tail = &history.pending()[1..];
    let mut combined = WorkingContext::new(bpe.digest(), bpe.vocab_size(), 1 + 2 * tail.len()).unwrap();
    combined.append_history(&history).unwrap();
    combined.mark_cached();
    combined.append_history(&history).unwrap();
    assert_eq!(combined.cached(), 1 + tail.len());
    assert_eq!(combined.pending(), tail);
    assert!(combined.append_history(&history).is_err());
    assert_eq!(combined.pending(), tail);
    let wrong = WorkingContext::new(Digest::of(b"wrong tokenizer"), bpe.vocab_size(), 128).unwrap();
    assert!(combined.append_history(&wrong).is_err());
    let (mut cached_history, _) = WorkingContext::replay_record(&bpe, 128, expected, data.as_slice(), 4096).unwrap();
    cached_history.mark_cached();
    let mut fresh = WorkingContext::new(bpe.digest(), bpe.vocab_size(), 128).unwrap();
    assert!(fresh.append_history(&cached_history).is_err());
    assert_eq!(fresh.pending(), &[BOS]);
}

#[test]
fn records_bind_every_byte_without_disclosing_payloads() {
    let data = record();
    let report = inspect_record(Cursor::new(&data), 4096).unwrap();
    assert_eq!(report.record_sha256, Digest::of(&data));
    assert_eq!(report.record_bytes, data.len() as u64);
    assert_eq!(report.checkpoint_sha256, Digest::of(b"checkpoint"));
    assert_eq!(report.user_turns, 1);
    assert_eq!(report.assistant_turns, 1);
    assert_eq!(report.assistant_tokens, 2);
    assert!(report.complete_pairs && report.timestamps_complete && report.timestamps_monotonic);
    assert_eq!(report.stop_counts[&Stop::EndOfTurn], 1);
    let output = serde_json::to_string(&report).unwrap();
    assert!(!output.contains("private user text") && !output.contains("private reply") && !output.contains("seed"));
    assert!(inspect_record(Cursor::new(&data), 10).is_err());
    assert!(inspect_record(Cursor::new(&data[..data.len()-1]), 4096).is_err());
}

#[test]
fn legacy_records_and_interrupted_pairs_have_explicit_status() {
    let data = record();
    let mut rows: Vec<serde_json::Value> = data.split(|&b| b == b'\n').filter(|l| !l.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap()).collect();
    rows[0].as_object_mut().unwrap().remove("created_unix_ms");
    rows[0].as_object_mut().unwrap().remove("context_tokens");
    rows[1].as_object_mut().unwrap().remove("recorded_unix_ms");
    rows[2].as_object_mut().unwrap().remove("recorded_unix_ms");
    let serialize = |rows: &[serde_json::Value]| rows.iter().map(|v| serde_json::to_string(v).unwrap() + "\n").collect::<String>();
    let legacy = inspect_record(Cursor::new(serialize(&rows)), 4096).unwrap();
    assert!(legacy.complete_pairs && !legacy.timestamps_complete);
    assert_eq!(legacy.context_tokens, None);
    let partial = inspect_record(Cursor::new(serialize(&rows[..2])), 4096).unwrap();
    assert!(!partial.complete_pairs);
    rows[2]["tokens"] = 5.into();
    assert!(inspect_record(Cursor::new(serialize(&rows)), 4096).is_err());
    rows[2]["tokens"] = 2.into();
    rows.swap(1, 2);
    assert!(inspect_record(Cursor::new(serialize(&rows)), 4096).is_err());
    rows.swap(1, 2);
    rows[0]["format_version"] = 9.into();
    assert!(inspect_record(Cursor::new(serialize(&rows)), 4096).is_err());
}

#[test]
fn lexical_retrieval_ranks_verified_records_and_binds_query_counts() {
    let query = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT,
        Representation::Text { text: Cow::Borrowed("PRIVATE reply private") }).unwrap()).unwrap();
    let first = record();
    let second = String::from_utf8(first.clone()).unwrap().replace("private reply", "another answer").into_bytes();
    let unrelated = String::from_utf8(second.clone()).unwrap().replace("private user text", "unrelated question").into_bytes();
    let a = Digest::of(b"episode a");
    let b = Digest::of(b"episode b");
    let c = Digest::of(b"episode c");
    let docs = [query.scan(b, Digest::of(&second), Cursor::new(&second), 4096).unwrap(),
        query.scan(c, Digest::of(&unrelated), Cursor::new(&unrelated), 4096).unwrap(),
        query.scan(a, Digest::of(&first), Cursor::new(&first), 4096).unwrap()];
    let hits = query.rank(&docs).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].episode, a);
    assert_eq!(hits[0].matched_terms, 2);
    assert!(hits[0].score > hits[1].score);
    assert!(query.scan(a, Digest::of(&second), Cursor::new(&first), 4096).is_err());
    let other = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT,
        Representation::Text { text: Cow::Borrowed("different terms") }).unwrap()).unwrap();
    assert!(other.rank(&docs).is_err());
}

#[test]
fn derived_index_scores_as_scans_and_forgets_removed_episodes() {
    use noetaryn_cognition::retrieval::LexicalIndex;
    let first = record();
    let variants = [("private reply", "another answer"), ("private user text", "unrelated question"), ("private", "public"), ("reply", "reply reply private")];
    let mut texts = vec![first.clone()];
    for (from, to) in variants {
        texts.push(String::from_utf8(first.clone()).unwrap().replace(from, to).into_bytes());
    }
    let episodes: Vec<Digest> = (0..texts.len()).map(|i| Digest::of(format!("episode {i}").as_bytes())).collect();
    let build = |order: &[usize]| {
        let mut index = LexicalIndex::default();
        for &i in order {
            index.insert(episodes[i], Digest::of(&texts[i]), Cursor::new(&texts[i]), 4096).unwrap();
        }
        index
    };
    let index = build(&[0, 1, 2, 3, 4]);
    assert_eq!(index.identity(), build(&[4, 2, 0, 3, 1]).identity(), "the order of insertion leaves no trace");
    for text in ["private reply", "PRIVATE question answer", "unrelated", "public reply text"] {
        let query = LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT, Representation::Text { text: Cow::Borrowed(text) }).unwrap()).unwrap();
        let scans: Vec<_> = (0..texts.len()).map(|i| query.scan(episodes[i], Digest::of(&texts[i]), Cursor::new(&texts[i]), 4096).unwrap()).collect();
        let (ranked, searched) = (query.rank(&scans).unwrap(), index.search(&query));
        assert_eq!(ranked.len(), searched.len(), "{text}");
        for (a, b) in ranked.iter().zip(&searched) {
            assert_eq!((a.episode, a.score.to_bits(), a.matched_terms), (b.episode, b.score.to_bits(), b.matched_terms), "{text}");
        }
    }
    let mut pruned = index.clone();
    assert!(pruned.remove(&episodes[2]) && !pruned.remove(&episodes[2]));
    assert!(!pruned.mentions(&episodes[2]) && index.mentions(&episodes[2]));
    assert_eq!(pruned.identity(), build(&[0, 1, 3, 4]).identity(), "removal equals a rebuild without the episode");
    let mut twice = index.clone();
    assert!(twice.insert(episodes[0], Digest::of(&texts[0]), Cursor::new(&texts[0]), 4096).is_err());
    assert!(twice.insert(Digest::of(b"forged"), Digest::of(&texts[1]), Cursor::new(&texts[0]), 4096).is_err(), "an unverified record is refused");
    assert_eq!(twice, index);
}
