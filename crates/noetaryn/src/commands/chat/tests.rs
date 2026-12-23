// SPDX-License-Identifier: Apache-2.0
use std::io::Cursor;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::Catalog;
use noetaryn_cognition::conversation::{RecordHeader, RecordTurn, Stop};

use noetaryn_cognition::answer::{frame, Exchange, ExchangeIndex, Statement, StatementIndex};
use noetaryn_cognition::reviewed::ReviewStatus;
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_learn::model::{generate_greedy, Layout, ModelConfig, Steps, Workspace};
use noetaryn_learn::training::{save_checkpoint, TrainConfig, TrainState};
use noetaryn_store::{CasOptions, Digest, LocalCas, ObjectStore};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};
use noetaryn_verify::time::Interval;

use super::*;

#[test]
fn sampling_is_greedy_or_a_seeded_draw_from_the_nucleus() {
    let greedy = Sampling { temperature: 0.0, top_p: 1.0, seed: 1 };
    assert_eq!(Sampler::new(greedy).next(&[1.0, 3.0, 3.0, 0.0]), 1, "the first largest logit");
    // Probabilities 1/4 and 3/4 at temperature 1.
    let logits = [0.0, 3f32.ln()];
    let full = Sampling { temperature: 1.0, top_p: 1.0, seed: 7 };
    let mut s = Sampler::new(full);
    let ones = (0..40_000).filter(|_| s.next(&logits) == 1).count();
    assert!((ones as f64 / 40_000.0 - 0.75).abs() < 0.01, "{ones}");
    let draws = |sampling: Sampling| {
        let mut s = Sampler::new(sampling);
        (0..64).map(|_| s.next(&[0.5, 0.0, 0.25, 0.1])).collect::<Vec<u32>>()
    };
    assert_eq!(draws(full), draws(full), "a seed fixes the draws");
    assert_ne!(draws(full), draws(Sampling { seed: 8, ..full }));
    let mut nucleus = Sampler::new(Sampling { top_p: 0.5, ..full });
    assert!((0..1000).all(|_| nucleus.next(&logits) == 1), "the most likely token alone holds half");
    for bad in [Sampling { temperature: -1.0, ..full }, Sampling { temperature: f64::NAN, ..full }, Sampling { top_p: 0.0, ..full }, Sampling { top_p: 1.5, ..full }] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

/// A tokenizer v2 in a new object store, and an untrained checkpoint that names it.
fn fixture(dir: &Path, tokenizer: bool) -> (Bpe, Layout, Vec<f32>) {
    let cas = LocalCas::init(dir.join("cas"), CasOptions::default()).unwrap();
    let mut counts = ChunkCounts::default();
    for i in 0..40 {
        counts.add(&format!("hello there, how are you {i}? I am well, thank you."));
    }
    let bpe = fit(&counts, 300).unwrap();
    cas.put_bytes(&bpe.spec_bytes()).unwrap();
    cas.put_bytes(&bpe.merges_bytes()).unwrap();
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 96, d_model: 32, n_layer: 2, n_head: 2, d_ff: 64, steps: Steps::Shared };
    let cfg = TrainConfig {
        model,
        seed: 3,
        steps: 1,
        batch_sequences: 1,
        lr: 1e-3,
        min_lr: 1e-4,
        warmup_steps: 0,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 1,
        eval_every: 0,
        checkpoint_every: 0,
        tokenizer: tokenizer.then(|| bpe.digest()),
        micro_batch: None,
        validation_sequences: None,
        corpus: None,
        dialogue_base: None, dialogue_packing: None, replay_per_million: None,
    };
    let layout = Layout::new(model);
    let state = TrainState::fresh(&layout, 3);
    let name = if tokenizer { "v2.safetensors" } else { "v1.safetensors" };
    save_checkpoint(&dir.join(name), &cfg, &layout, &state).unwrap();
    (bpe, layout, state.params)
}

fn args(dir: &Path, checkpoint: &str, record: Option<&str>) -> ChatArgs {
    ChatArgs {
        checkpoint: dir.join(checkpoint),
        cas: dir.join("cas"),
        temperature: 0.0,
        top_p: 1.0,
        seed: 1,
        max_new: 6,
        max_seconds: 30.0,
        record: record.map(|r| dir.join(r)),
        memory_top: 4,
        learn_as: None,
        retain_days: 365,
        device: 0,
    }
}

fn statement(subject: &str, object: &str, status: ReviewStatus) -> Statement {
    Statement { manifest: Digest::of(subject.as_bytes()), status, subject: subject.into(), relation: "home_city".into(), object: object.into(), validity: Interval::ALWAYS }
}

fn memory(statements: &[Statement]) -> Memory {
    let mut index = StatementIndex::default();
    for s in statements {
        index.insert(s.clone());
    }
    Memory { index, exchanges: ExchangeIndex::default(), top: 4 }
}

#[test]
fn turns_are_framed_with_retrieved_statements_and_exact_values() {
    assert_eq!(frame("hello there", &[], None), "hello there");
    let ada = statement("Ada Lovelace", "London", ReviewStatus::Supported);
    let framed = frame("What is 17 * 23?", &[&ada], None);
    assert_eq!(framed, "Memory:\nAda Lovelace home city London (review=supported)\nExact value: 391\nQuestion:\nWhat is 17 * 23?");
    let earlier = Exchange { episode: Digest::of(b"e"), turn: 0, user: "my cat is Miso".into(), assistant: "é".repeat(200) };
    let framed = frame("what is my cat called", &[], Some(&earlier));
    assert_eq!(framed, format!("Memory:\nEarlier conversation:\nUser: my cat is Miso\nAssistant: {}\nQuestion:\nwhat is my cat called", "é".repeat(160)));
    let m = memory(&[ada.clone(), statement("Alan Turing", "Wilmslow", ReviewStatus::Disputed)]);
    assert_eq!(m.retrieve("Where does Ada Lovelace live?", None, 0)[0], &ada);
    assert_eq!(m.retrieve("And where does she live?", Some("Tell me about Ada Lovelace"), 0)[0], &ada, "a follow-up finds its subject in the turn before");
}

#[test]
fn a_conversation_decodes_like_the_cpu_model_and_is_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let (bpe, layout, params) = fixture(dir.path(), true);
    if let Err(e) = InferEngine::for_prompts(&layout, &params, 0, 1) {
        eprintln!("SKIPPED: {e}");
        return;
    }
    let mut out = Vec::new();
    let mut none = memory(&[]);
    converse(&args(dir.path(), "v2.safetensors", Some("talk.jsonl")), &mut none, None, Cursor::new("hello there\n\nhow are you\n"), &mut out).unwrap();
    let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
    assert_eq!(lines.len(), 4, "a reply and its standing per non-empty line: {lines:?}");
    assert_eq!((lines[1], lines[3]), ("# unverified", "# unverified"));

    // The first reply, greedily on the CPU, up to the first special token.
    let mut prompt = vec![BOS, USER];
    bpe.encoder().text("hello there", &mut prompt);
    prompt.extend([END_OF_TURN, ASSISTANT]);
    let cpu = generate_greedy(&layout, &params, &mut Workspace::new(&layout.config), &prompt, 6, END_OF_TURN);
    let cut: Vec<u32> = cpu.into_iter().take_while(|t| !(BOS..FIRST_MERGE).contains(t)).collect();
    assert_eq!(lines[0], String::from_utf8_lossy(&bpe.decode(&cut).unwrap()));

    let record = std::fs::read_to_string(dir.path().join("talk.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = record.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(rows.len(), 5, "a header and four turns");
    assert_eq!(rows[0]["tokenizer"], bpe.digest().to_hex());
    assert!(rows[0]["created_unix_ms"].as_u64().unwrap() > 0);
    assert!(rows[1..].iter().all(|r| r["recorded_unix_ms"].as_u64().is_some()));
    assert_eq!(std::fs::metadata(dir.path().join("talk.jsonl")).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!((rows[1]["role"].as_str(), rows[2]["role"].as_str()), (Some("user"), Some("assistant")));
    assert!(rows[2]["tokens"].as_u64().unwrap() <= 6);
    let summary = noetaryn_cognition::conversation::inspect_record(Cursor::new(record.as_bytes()), 1024 * 1024).unwrap();
    assert!(summary.complete_pairs && summary.timestamps_complete);
    assert_eq!(summary.assistant_turns, 2);
    assert_eq!(summary.context_tokens, Some(layout.config.ctx));

    // The untrained model cannot state the exact value, so the Brain does.
    let mut out = Vec::new();
    converse(&args(dir.path(), "v2.safetensors", None), &mut none, None, Cursor::new("what is 17 * 23\n"), &mut out).unwrap();
    assert_eq!(std::str::from_utf8(&out).unwrap(), "The exact value is 391.\n# exact 391 (corrected)\n");
    let refused = |a: &ChatArgs, input: &str| converse(a, &mut memory(&[]), None, Cursor::new(input.to_owned()), Vec::new()).is_err();
    assert!(refused(&args(dir.path(), "v2.safetensors", Some("talk.jsonl")), "hi\n"), "a record is never overwritten");
    assert!(refused(&args(dir.path(), "v2.safetensors", None), &format!("{}\n", "you are ".repeat(80))), "past the context");
    fixture(dir.path(), false);
    assert!(refused(&args(dir.path(), "v1.safetensors", None), "hi\n"), "tokenizer v1 has no roles");
}

#[test]
fn turn_reader_bounds_bytes_and_preserves_line_behavior() {
    use super::command::read_turn;
    let mut input = Cursor::new(b"abc\r\nz\n");
    assert_eq!(read_turn(&mut input, 3).unwrap().as_deref(), Some("abc"));
    assert_eq!(read_turn(&mut input, 3).unwrap().as_deref(), Some("z"));
    assert!(read_turn(&mut input, 3).unwrap().is_none());
    let mut oversized = Cursor::new(vec![b'x'; 10_000]);
    assert!(read_turn(&mut oversized, 3).is_err());
    assert!(oversized.position() <= 5);
    assert!(read_turn(&mut Cursor::new([0xff, b'\n']), 3).is_err());
    let directory = tempfile::tempdir().unwrap();
    let mut a = args(directory.path(), "absent.safetensors", None);
    a.max_seconds = f64::INFINITY;
    assert!(converse(&a, &mut memory(&[]), None, Cursor::new("hello\n"), Vec::new()).unwrap_err().to_string().contains("finite"));
}

#[test]
fn taught_facts_pass_admission_and_join_the_memory() {
    assert_eq!(taught("hello"), None);
    assert_eq!(taught("/learning a | b | c"), None);
    assert_eq!(taught("/learn a | b | c"), Some(Ok(["a", "b", "c"])));
    let Some(cluster) = TestCluster::start() else { return };
    let dir = tempfile::tempdir().unwrap();
    let (bpe, layout, _) = fixture(dir.path(), true);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async { Catalog::connect(&cluster.spec("noetaryn")).await.unwrap().migrate().await.unwrap() });
    // The recorded exchange every taught fact cites.
    let checkpoint = dir.path().join("v2.safetensors");
    let record = dir.path().join("talk.jsonl");
    let now = unix_ms().unwrap();
    let header = RecordHeader::new(Digest::of(&std::fs::read(&checkpoint).unwrap()), bpe.digest(), 0, now, layout.config.ctx,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 1 }, Limits { max_new: 6, max_seconds: 30.0 }).unwrap();
    let mut recorder = Recorder::create(&record, &header).unwrap();
    recorder.turn(&RecordTurn::User { text: "hello there".into(), recorded_unix_ms: Some(now) }).unwrap();
    recorder.turn(&RecordTurn::Assistant { text: "hello".into(), tokens: 1, stop: Stop::EndOfTurn, recorded_unix_ms: Some(now + 1), seconds: 0.1 }).unwrap();
    let cas = Arc::new(LocalCas::open(dir.path().join("cas"), CasOptions::default()).unwrap());
    let mut learner = Learner::open(&cluster.spec("noetaryn"), cas.clone(), &checkpoint, "fixture owner", 30, record).unwrap();
    let mut memory = memory(&[]);
    let mut teach_line = |line: &str, exchanges| teach(Some(&mut learner), &mut memory, line, taught(line).unwrap(), exchanges);
    assert_eq!(teach_line("/learn Ada Lovelace | birth year | 1815", 0), "# not learned: the conversation has no exchange to cite yet");
    let learned = teach_line("/learn Ada Lovelace | birth year | 1815", 1);
    assert!(learned.starts_with("# learned "), "{learned}");
    let duplicate = teach_line("/learn Ada Lovelace | birth year | 1815", 1);
    assert!(duplicate.starts_with("# not learned: ") && duplicate.contains("duplicate"), "{duplicate}");
    let conflict = teach_line("/learn Ada Lovelace | birth year | 1816", 1);
    assert!(conflict.starts_with("# not learned: ") && conflict.contains("conflicts with active claims"), "{conflict}");
    assert_eq!(teach_line("/learn two | parts", 1), "# not learned: write /learn subject | relation | object");
    let hits = memory.retrieve("What is the birth year of Ada Lovelace?", None, now as i64);
    assert_eq!((hits.len(), hits[0].object.as_str(), hits[0].status), (1, "1815", ReviewStatus::Supported));
    assert!(teach(None, &mut memory, "/learn a | b | c", Ok(["a", "b", "c"]), 1).contains("--learn-as"));
    let reloaded = runtime.block_on(async {
        let mut catalog = Catalog::open_read_only(&cluster.spec("noetaryn")).await.unwrap();
        Memory::load(&mut catalog, cas, 4).await.unwrap()
    });
    assert_eq!(reloaded.index.len(), 1, "the learned fact persists in the catalog");
}
