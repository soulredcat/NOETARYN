// SPDX-License-Identifier: Apache-2.0
//! B1 evaluator commands. The researcher declares corpus lineage and rules,
//! while the examiner supplies the questions in the private state directory.
//! The signed logs contain aggregates only.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::time::Instant;

use noetaryn_eval::conversation::{conversation_decision, prompts, score_conversation, ConversationBinding, ConversationExam, ConversationMetrics};
use noetaryn_eval::custody::{check_name, ensure_dir, invalid, write_new, State};
use noetaryn_eval::sign::Envelope;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::Digest;
use noetaryn_store::formats::safetensors::MAX_HEADER_BYTES;
use serde_json::{json, Value};

use crate::cli::*;

const MAX_BINDING_BYTES: u64 = 8 << 20;
const MAX_QUESTIONS_BYTES: u64 = 64 << 20;

struct DeclaredConversation {
    dir: PathBuf,
    binding: ConversationBinding,
    sha256: Digest,
}

impl DeclaredConversation {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let binding: ConversationBinding = serde_json::from_slice(&fs::read(dir.join("binding.json"))?).map_err(|_| invalid("invalid conversation binding in state"))?;
        let sha256 = Digest::of(&serde_json::to_vec(&binding.protocol).map_err(io::Error::other)?);
        Ok(Self { dir, binding, sha256 })
    }

    fn log_path(&self) -> PathBuf {
        self.dir.join("log.jsonl")
    }

    fn entries(&self) -> io::Result<Vec<(Envelope, Value)>> {
        log::entries(&self.log_path())
    }

    fn record(&self, state: &State, kind: &str, body: Value) -> io::Result<()> {
        let subject = json!({"name": self.binding.protocol.name, "sha256": self.sha256});
        print_json(&log::record(state, &self.log_path(), kind, ("protocol", subject), body)?)
    }

    fn exam(&self) -> io::Result<ConversationExam> {
        let bytes = fs::read(self.dir.join("exam.json"))?;
        if Digest::of(&bytes) != self.binding.protocol.questions_sha256 {
            return Err(invalid("private conversation exam digest mismatch"));
        }
        serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private conversation exam"))
    }
}

pub(in crate::cli) fn declare(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let bytes = read_stdin(MAX_BINDING_BYTES)?;
    let binding: ConversationBinding = serde_json::from_slice(&bytes).map_err(|e| invalid(format!("conversation binding: {e}")))?;
    binding.validate()?;
    if binding.protocol.name != name {
        return Err(invalid("binding declares another protocol"));
    }
    let checked = pools::checked_pool(state, &binding.protocol.pool, binding.protocol.training_pool)?;
    let dir = state.protocol_dir(name)?;
    let path = dir.join("binding.json");
    if path.exists() {
        if fs::read(&path)? != bytes {
            return Err(invalid("protocol name is already used"));
        }
    } else {
        ensure_dir(&state.root().join("protocols"))?;
        ensure_dir(&dir)?;
        // A crash may leave the directory or the staged binding. A synthetic
        // protocol or any other state under this name is not ours to adopt.
        for entry in fs::read_dir(&dir)? {
            if entry?.file_name() != ".binding.json.tmp" {
                return Err(invalid("protocol name is already used"));
            }
        }
        write_new(&path, &bytes)?;
    }
    let d = DeclaredConversation::open(state, name)?;
    if let Some((env, _)) = d.entries()?.into_iter().find(|(_, s)| s["kind"] == "declare-conversation") {
        return print_json(&env);
    }
    d.record(state, "declare-conversation", json!({
        "binding_sha256": Digest::of(&bytes),
        "score_receipt_version": CONVERSATION_SCORE_RECEIPT_VERSION,
        "corpus": {"heldout_pool": checked.pool, "training_pool": binding.protocol.training_pool,
            "token_manifest": binding.protocol.token_manifest, "tokenizer": binding.protocol.tokenizer,
            "training_pool_receipt_sha256": checked.training_receipt},
        "role_slots": binding.protocol.slots(),
        "questions_sha256": binding.protocol.questions_sha256,
    }))
}

/// The examiner places this file through operating-system access. The
/// researcher can invoke the evaluator, but has no command to create it.
fn authored_questions(state: &State, name: &str) -> io::Result<Vec<u8>> {
    let dir = state.root().join("conversation-exams");
    noetaryn_eval::custody::check_private_dir(&dir)?;
    let path = dir.join(format!("{name}.json"));
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.uid() != fs::metadata(&dir)?.uid() || metadata.mode() & 0o077 != 0 {
        return Err(invalid("examiner questions must be a private regular file owned by the evaluator"));
    }
    let mut bytes = Vec::new();
    fs::File::open(&path)?.take(MAX_QUESTIONS_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_QUESTIONS_BYTES {
        return Err(invalid("private conversation exam exceeds its byte limit"));
    }
    Ok(bytes)
}

pub(in crate::cli) fn seal(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredConversation::open(state, name)?;
    let entries = d.entries()?;
    if !entries.iter().any(|(_, s)| s["kind"] == "declare-conversation") {
        return Err(invalid("conversation protocol has no declaration receipt"));
    }
    if entries.iter().any(|(_, s)| s["kind"] == "seal-conversation") {
        return Err(invalid("conversation exam already sealed"));
    }
    let p = &d.binding.protocol;
    let checked = pools::checked_pool(state, &p.pool, p.training_pool)?;
    let path = d.dir.join("exam.json");
    let bytes = if path.exists() { fs::read(&path)? } else { authored_questions(state, name)? };
    if Digest::of(&bytes) != p.questions_sha256 {
        return Err(invalid("private questions do not match the pre-registered digest"));
    }
    let exam: ConversationExam = serde_json::from_slice(&bytes).map_err(|_| invalid("invalid private conversation exam"))?;
    exam.validate(&checked.held)?;
    let bpe = d.binding.validate()?;
    let longest = prompts(&exam, &bpe).iter().map(Vec::len).max().unwrap_or(0);
    if p.roles.values().any(|r| longest + p.max_answer_tokens > r.model.ctx) {
        return Err(invalid("a declared role's context is shorter than the private questions require"));
    }
    if !path.exists() {
        write_new(&path, &bytes)?;
    }
    d.record(state, "seal-conversation", json!({
        "exam": {"sha256": p.questions_sha256, "tasks": exam.counts()},
        "heldout_articles": checked.held.iter().filter(|d| !d.body.is_dialogue()).count(),
        "heldout_dialogues": checked.held.iter().filter(|d| d.body.is_dialogue()).count(),
        "training_pool_receipt_sha256": checked.training_receipt,
    }))
}

pub(in crate::cli) fn score(state: &State, name: &str, role: &str, label: &str) -> io::Result<()> {
    check_name("label", label, 64)?;
    let _lock = state.lock()?;
    let d = DeclaredConversation::open(state, name)?;
    let p = &d.binding.protocol;
    let entries = d.entries()?;
    if !entries.iter().any(|(_, s)| s["kind"] == "seal-conversation") {
        return Err(invalid("seal the conversation exam before scoring"));
    }
    let r = p.roles.get(role).ok_or_else(|| invalid("unknown conversation role"))?;
    let scores: Vec<_> = entries.iter().map(|(_, s)| s).filter(|s| s["kind"] == "score-conversation").collect();
    if scores.iter().filter(|s| s["role"] == role).count() >= r.slots as usize || scores.iter().any(|s| s["label"] == label) {
        return Err(invalid("role slots exhausted or label already scored"));
    }
    let limit = r.model.parameter_count().and_then(|n| (n as u64).checked_mul(12))
        .and_then(|n| n.checked_add(MAX_HEADER_BYTES + 8)).ok_or_else(|| invalid("candidate size overflows"))?;
    let bytes = read_stdin(limit.min(MAX_INPUT_BYTES))?;
    let digest = Digest::of(&bytes);
    let sha = digest.to_hex();
    if scores.iter().any(|s| s["candidate"]["sha256"] == sha) {
        return Err(invalid("checkpoint already scored in this protocol"));
    }
    let loaded = load_frozen_checkpoint(&bytes)?;
    let candidate_bytes = bytes.len();
    drop(bytes);
    let cfg = &loaded.config;
    if cfg.tokenizer != Some(p.tokenizer) || cfg.corpus.as_ref().is_none_or(|c| c.token_manifest != p.token_manifest || !c.selection.is_all() || c.valid_per_million != p.valid_per_million)
        || cfg.model != r.model || cfg.steps != r.training_steps || loaded.step != r.training_steps
    {
        return Err(invalid("candidate does not match the declared corpus, tokenizer, shape or completed training steps"));
    }
    match (&r.base_role, cfg.dialogue_base) {
        (None, None) => {}
        (Some(base), Some(checkpoint)) if scores.iter().any(|s| s["role"] == base.as_str() && s["candidate"]["sha256"] == checkpoint.to_hex()) => {}
        _ => return Err(invalid("candidate objective or base checkpoint does not match a scored base role")),
    }
    let checked = pools::checked_pool(state, &p.pool, p.training_pool)?;
    let exam = d.exam()?;
    let bpe = d.binding.validate()?;
    let started = Instant::now();
    let mut device = InferEngine::new(&loaded.layout, &loaded.params, 0, EVALUATION_SHARE)?;
    let metrics = score_conversation(&mut device, &checked.held, &exam, &bpe, cfg.model.ctx, p.max_answer_tokens, threads())?;
    d.record(state, "score-conversation", json!({
        "role": role, "label": label, "exam": {"sha256": p.questions_sha256},
        "score_receipt_version": CONVERSATION_SCORE_RECEIPT_VERSION,
        "candidate": {"sha256": digest, "parameters": loaded.layout.total, "bytes": candidate_bytes,
            "model": cfg.model, "training_steps": cfg.steps, "checkpoint_step": loaded.step,
            "token_manifest": p.token_manifest, "tokenizer": p.tokenizer, "valid_per_million": p.valid_per_million,
            "base_checkpoint": cfg.dialogue_base, "train_config_sha256": Digest::of(&serde_json::to_vec(cfg).map_err(io::Error::other)?)},
        "training_pool_receipt_sha256": checked.training_receipt, "scoring": "cuda",
        "metrics": metrics, "seconds": started.elapsed().as_secs_f64(),
    }))
}

pub(in crate::cli) fn decide(state: &State, name: &str) -> io::Result<()> {
    let _lock = state.lock()?;
    let d = DeclaredConversation::open(state, name)?;
    let entries = d.entries()?;
    if entries.iter().any(|(_, s)| s["kind"] == "decision-conversation") {
        return Err(invalid("conversation decision already recorded"));
    }
    let mut by_role: BTreeMap<String, Vec<(String, ConversationMetrics)>> = BTreeMap::new();
    let mut receipts = Vec::new();
    for (env, s) in entries.iter().filter(|(_, s)| s["kind"] == "score-conversation") {
        let role = s["role"].as_str().ok_or_else(|| invalid("invalid score role"))?;
        let label = s["label"].as_str().ok_or_else(|| invalid("invalid score label"))?;
        let metrics = serde_json::from_value(s["metrics"].clone()).map_err(io::Error::other)?;
        by_role.entry(role.to_owned()).or_default().push((label.to_owned(), metrics));
        receipts.push(json!({"sequence": s["sequence"], "role": role, "label": label,
            "candidate_sha256": s["candidate"]["sha256"], "statement_sha256": Digest::of(env.statement.as_bytes())}));
    }
    let outcome = conversation_decision(&d.binding.protocol, &by_role).map_err(invalid)?;
    d.record(state, "decision-conversation", json!({"exam": {"sha256": d.binding.protocol.questions_sha256}, "receipts": receipts, "outcome": outcome}))
}

pub(in crate::cli) fn status(state: &State, name: &str) -> io::Result<()> {
    let d = DeclaredConversation::open(state, name)?;
    let entries = d.entries()?;
    let roles: BTreeMap<_, _> = d.binding.protocol.roles.iter().map(|(name, role)| {
        let scored = entries.iter().filter(|(_, s)| s["kind"] == "score-conversation" && s["role"] == name.as_str()).count();
        (name, json!({"slots": role.slots, "scored": scored}))
    }).collect();
    print_json(&json!({"protocol": {"name": name, "sha256": d.sha256}, "roles": roles,
        "sealed": entries.iter().any(|(_, s)| s["kind"] == "seal-conversation"),
        "decided": entries.iter().any(|(_, s)| s["kind"] == "decision-conversation"), "statements": entries.len()}))
}
