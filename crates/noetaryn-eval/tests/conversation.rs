// SPDX-License-Identifier: Apache-2.0
//! The real evaluator commands in a generated private state directory:
//! corpus exclusion, sealed authored questions, candidate slots and receipts.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use noetaryn_eval::conversation::{ConversationBinding, ConversationExam, ConversationProtocol, ConversationRole, ConversationTask, ResponseFormat};
use noetaryn_eval::protocol::{Purpose, Rule};
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::corpus::tokens::TOKENS_FORMAT;
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::training::{checkpoint_bytes, CorpusInput, TrainConfig, TrainState};
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_text::{write_pool, Body, Document, Turn};
use noetaryn_tokenizer::bpe::{fit, ChunkCounts};
use serde_json::Value;

fn invoke(state: &Path, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_noetaryn-evaluator"))
        .env("NOETARYN_EVAL_STATE", state).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let written = child.stdin.take().unwrap().write_all(input);
    let output = child.wait_with_output().unwrap();
    if let Err(e) = written {
        assert!(e.kind() == std::io::ErrorKind::BrokenPipe && !output.status.success(), "{e}");
    }
    output
}

fn successful(output: Output) -> Vec<u8> {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    output.stdout
}

fn stored(cas: &LocalCas, role: &str, bytes: &[u8]) -> ObjectRef {
    let r = cas.put_bytes(bytes).unwrap();
    ObjectRef { role: role.into(), sha256: r.digest, bytes: r.bytes }
}

fn corpus() -> Vec<Document> {
    (0..48).flat_map(|i| {
        let unique = |tag: &str| (0..32).map(|j| format!("{tag}{i}word{j}")).collect::<Vec<_>>().join(" ");
        let bodies = [Body::Article { text: unique("article") }, Body::Dialogue { turns: vec![
            Turn { role: "user".into(), text: unique("question") },
            Turn { role: "assistant".into(), text: unique("answer") },
        ] }];
        bodies.into_iter().enumerate().map(move |(j, body)| Document {
            source_sha256: Digest::of(b"generated fixture"), key: format!("{i}-{j}"), content_sha256: body.digest(), body,
        })
    }).collect()
}

fn pool(cas: &LocalCas, docs: &[Document], split: &str, parents: Vec<Digest>) -> (Digest, Vec<u8>) {
    let refs = [false, true].into_iter().map(|dialogue| {
        let mut bytes = Vec::new();
        for doc in docs.iter().filter(|d| d.body.is_dialogue() == dialogue) {
            serde_json::to_writer(&mut bytes, doc).unwrap();
            bytes.push(b'\n');
        }
        stored(cas, if dialogue { "dialogues" } else { "articles" }, &bytes)
    }).collect();
    let attributes = BTreeMap::from([("encoding".to_owned(), "utf8-jsonl".to_owned()), ("split".into(), split.into())]);
    let encoded = Manifest::new(ManifestKind::Dataset, parents, refs, attributes).unwrap().encode().unwrap();
    let digest = cas.put_bytes(&encoded.bytes).unwrap().digest;
    let mut bytes = Vec::new();
    write_pool(cas, &digest, &mut bytes).unwrap();
    (digest, bytes)
}

fn question_file(held: &[Document]) -> Vec<u8> {
    let article = held.iter().find(|d| !d.body.is_dialogue()).unwrap();
    let body = article.body.text();
    let context = body.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
    let answer = context.split_whitespace().next().unwrap().to_owned();
    serde_json::to_vec(&ConversationExam { format: "noetaryn.conversation-exam".into(), format_version: 1,
        tasks: vec![
            ConversationTask::Factual { id: "fact".into(), article: article.id(), context: context.clone(), question: "Which word appears first?".into(), answers: vec![answer] },
            ConversationTask::Format { id: "format".into(), instruction: "Return a JSON object with the key value.".into(), requirement: ResponseFormat::JsonObject { keys: vec!["value".into()] } },
            ConversationTask::Abstention { id: "abstain".into(), article: article.id(), context, question: "What is the island's population?".into(), answers: vec!["I do not know.".into()] },
        ],
    }).unwrap()
}

fn binding(cas: &LocalCas, train: Digest, rest: &[Document], questions: &[u8]) -> ConversationBinding {
    let mut counts = ChunkCounts::default();
    for d in rest { for text in d.body.texts() { counts.add(text); } }
    let bpe = fit(&counts, 300).unwrap();
    let attrs = BTreeMap::from([("tokenizer".to_owned(), bpe.digest().to_hex())]);
    let tokenizer = Manifest::new(ManifestKind::Tokenizer, vec![train], vec![
        stored(cas, "spec", &bpe.spec_bytes()), stored(cas, "merges", &bpe.merges_bytes()),
    ], attrs.clone()).unwrap().encode().unwrap();
    let mut attrs = attrs;
    attrs.insert("format".into(), TOKENS_FORMAT.into());
    let tokens = Manifest::new(ManifestKind::Tokens, vec![train, tokenizer.digest], vec![stored(cas, "dialogues", b"fixture shard")], attrs).unwrap().encode().unwrap();
    let model = ModelConfig { vocab: bpe.vocab_size() as usize, ctx: 256, d_model: 32, n_layer: 1, n_head: 1, d_ff: 64, steps: Steps::Shared };
    let roles = BTreeMap::from([
        ("base".into(), ConversationRole { slots: 1, model, training_steps: 1, base_role: None }),
        ("dialogue".into(), ConversationRole { slots: 1, model, training_steps: 1, base_role: Some("base".into()) }),
    ]);
    let protocol = ConversationProtocol {
        format: "noetaryn.conversation-protocol".into(), format_version: 1, name: "b1".into(), pool: "b1-pool".into(),
        training_pool: train, token_manifest: tokens.digest, tokenizer_manifest: tokenizer.digest, tokenizer: bpe.digest(),
        valid_per_million: 1000, questions_sha256: Digest::of(questions), max_answer_tokens: 16, roles,
        rules: vec![Rule::AtLeast { id: "minimum".into(), purpose: Purpose::Validity, metric: "factual".into(), candidates: "dialogue".into(), threshold: 0.0 }],
    };
    ConversationBinding { protocol, token_manifest_json: String::from_utf8(tokens.bytes).unwrap(), tokenizer_manifest_json: String::from_utf8(tokenizer.bytes).unwrap(), tokenizer_spec_json: String::from_utf8(bpe.spec_bytes()).unwrap(), merges: bpe.merges_bytes() }
}

fn checkpoint(p: &ConversationProtocol, base: Option<Digest>) -> (TrainConfig, Layout, TrainState, Vec<u8>) {
    let cfg = TrainConfig {
        model: p.roles["base"].model, seed: 1, steps: 1, batch_sequences: 1, lr: 0.001, min_lr: 0.0001, warmup_steps: 0,
        weight_decay: 0.1, beta1: 0.9, beta2: 0.95, eps: 1e-8, grad_clip: 1.0, log_every: 1,
        eval_every: 1, checkpoint_every: 1, tokenizer: Some(p.tokenizer), micro_batch: Some(1), validation_sequences: None,
        corpus: Some(CorpusInput { token_manifest: p.token_manifest, selection: Default::default(), valid_per_million: p.valid_per_million }), dialogue_base: base, dialogue_packing: None, replay_per_million: None,
    };
    let layout = Layout::new(cfg.model);
    let mut state = TrainState::fresh(&layout, cfg.seed);
    state.step = 1;
    let bytes = checkpoint_bytes(&cfg, &layout, &state).unwrap();
    (cfg, layout, state, bytes)
}

#[test]
fn conversation_protocol_requires_clean_pool_sealed_exam_and_base_lineage() {
    let tmp = tempfile::tempdir().unwrap();
    let state = tmp.path().join("state");
    fs::create_dir(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();
    let schema = successful(invoke(&state, &["conversation-version"], b""));
    assert_eq!(serde_json::from_slice::<Value>(&schema).unwrap()["score_receipt_version"], 2);
    successful(invoke(&state, &["init"], b""));
    let cas = LocalCas::init(tmp.path().join("cas"), Default::default()).unwrap();
    let docs = corpus();
    let (unsplit, stream) = pool(&cas, &docs, "unsplit", vec![]);
    successful(invoke(&state, &["holdout", "--name", "b1-pool", "--pool", &unsplit.to_hex(), "--articles-per-million", "500000", "--dialogues-per-million", "500000"], &stream));
    let keys = String::from_utf8(successful(invoke(&state, &["heldout-keys", "--name", "b1-pool"], b""))).unwrap();
    let keys: BTreeSet<_> = keys.lines().collect();
    let (held, rest): (Vec<_>, Vec<_>) = docs.into_iter().partition(|d| keys.contains(d.id().as_str()));
    let (train, stream) = pool(&cas, &rest, "train", vec![unsplit]);
    let questions = question_file(&held);
    let b = binding(&cas, train, &rest, &questions);
    assert!(b.validate().is_ok());
    let mut wrong = serde_json::to_value(&b).unwrap();
    wrong["protocol"]["training_pool"] = serde_json::to_value(Digest::of(b"wrong parent")).unwrap();
    assert!(serde_json::from_value::<ConversationBinding>(wrong).unwrap().validate().is_err());
    let bytes = serde_json::to_vec(&b).unwrap();
    let declare = ["declare-conversation", "--protocol", "b1"];
    let seal = ["seal-conversation", "--protocol", "b1"];
    assert!(!invoke(&state, &declare, &bytes).status.success());
    successful(invoke(&state, &["check-pool", "--name", "b1-pool", "--train", &train.to_hex()], &stream));
    successful(invoke(&state, &declare, &bytes));
    assert!(!invoke(&state, &seal, b"").status.success());
    let dir = state.join("conversation-exams");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let file = dir.join("b1.json");
    fs::write(&file, b"wrong digest").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(!invoke(&state, &seal, b"").status.success());
    fs::write(&file, questions).unwrap();
    successful(invoke(&state, &seal, b""));
    assert!(!invoke(&state, &seal, b"").status.success());
    let decide = ["decide-conversation", "--protocol", "b1"];
    assert!(!invoke(&state, &decide, b"").status.success());
    let (base_config, layout, weights, base) = checkpoint(&b.protocol, None);
    let (tuned_config, _, _, tuned) = checkpoint(&b.protocol, Some(Digest::of(&base)));
    let score = |role: &str, label: &str, bytes: &[u8]| invoke(&state, &["score-conversation", "--protocol", "b1", "--role", role, "--label", label], bytes);
    assert!(!score("dialogue", "tuned", &tuned).status.success());
    let gpu = InferEngine::new(&layout, &weights.params, 0, EVALUATION_SHARE);
    let have_gpu = gpu.is_ok();
    drop(gpu);
    if have_gpu {
        let base_receipt = successful(score("base", "base", &base));
        assert!(!score("base", "duplicate", &base).status.success());
        let tuned_receipt = successful(score("dialogue", "tuned", &tuned));
        for (receipt, config) in [(base_receipt, base_config), (tuned_receipt, tuned_config)] {
            let env: Value = serde_json::from_slice(&receipt).unwrap();
            let score: Value = serde_json::from_str(env["statement"].as_str().unwrap()).unwrap();
            let candidate = &score["candidate"];
            assert_eq!(score["score_receipt_version"], 2);
            assert_eq!(candidate["train_config_sha256"], Digest::of(&serde_json::to_vec(&config).unwrap()).to_hex());
            assert_eq!(candidate["token_manifest"], b.protocol.token_manifest.to_hex());
            assert_eq!(candidate["base_checkpoint"], serde_json::to_value(config.dialogue_base).unwrap());
            assert!(candidate.get("seed").is_none());
            assert!(candidate.get("train_config").is_none());
        }
        let outcome = successful(invoke(&state, &decide, b""));
        let envelope: Value = serde_json::from_slice(&outcome).unwrap();
        let body: Value = serde_json::from_str(envelope["statement"].as_str().unwrap()).unwrap();
        assert_eq!(body["outcome"]["valid"], true);
        eprintln!("Both frozen fixture checkpoints were scored on CUDA; conversation decision recorded.");
    } else {
        eprintln!("SKIPPED CUDA scoring: no usable device; declaration and sealing were verified.");
    }
    let log = successful(invoke(&state, &["log", "--protocol", "b1"], b""));
    assert_eq!(String::from_utf8_lossy(&log).lines().count(), if have_gpu { 5 } else { 2 });
    assert!(!String::from_utf8_lossy(&log).contains("Which word appears first?"));
    let allowed = tmp.path().join("allowed_signers");
    fs::write(&allowed, successful(invoke(&state, &["public-key"], b""))).unwrap();
    let receipts = tmp.path().join("receipts.jsonl");
    fs::write(&receipts, log).unwrap();
    successful(invoke(&state, &["verify", "--allowed-signers", allowed.to_str().unwrap(), receipts.to_str().unwrap()], b""));
}
