// SPDX-License-Identifier: Apache-2.0
//! Runs one command.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::time::Instant;

use noetaryn_eval::custody::{self, ensure_dir, invalid, write_new, State};
use noetaryn_eval::exam::{self, Exam, ExamMetrics, Exposure, ExposureSet, ExposureSummary};
use noetaryn_eval::holdout::Rates;
use noetaryn_eval::protocol::{decide, Protocol, Scoring};
use noetaryn_eval::sign::{self};
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::scoring::ModelScorer;
use noetaryn_learn::training::load_frozen_checkpoint;
use noetaryn_store::Digest;
use serde_json::{json, Value};

use super::*;

pub(crate) fn run(cli: Cli) -> io::Result<()> {
    if let Cmd::Verify { allowed_signers, files } = &cli.cmd {
        return verify(allowed_signers, files);
    }
    if matches!(&cli.cmd, Cmd::ConversationVersion) {
        return print_json(&json!({"score_receipt_version": CONVERSATION_SCORE_RECEIPT_VERSION}));
    }
    let state = State::open()?;
    match cli.cmd {
        Cmd::Init => {
            let _lock = state.lock()?;
            let key = state.key_path();
            ensure_dir(key.parent().ok_or_else(|| invalid("key path"))?)?;
            let created = !key.exists();
            if created {
                sign::generate_key(&key)?;
            }
            ensure_dir(&state.root().join("protocols"))?;
            print_json(&json!({"created": created, "allowed_signers": sign::allowed_signers_line(&key)?, "binary_sha256": binary_sha256()?}))
        }
        Cmd::PublicKey => {
            println!("{}", sign::allowed_signers_line(&state.key_path())?);
            Ok(())
        }
        Cmd::Declare { protocol } => {
            let _lock = state.lock()?;
            let bytes = read_stdin(MAX_PROTOCOL_BYTES)?;
            let parsed: Protocol = serde_json::from_slice(&bytes).map_err(|e| invalid(format!("protocol: {e}")))?;
            parsed.validate().map_err(invalid)?;
            if parsed.name != protocol {
                return Err(invalid(format!("the file declares {}, not {protocol}", parsed.name)));
            }
            let dir = state.protocol_dir(&protocol)?;
            if dir.exists() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("protocol {protocol} is already declared")));
            }
            ensure_dir(&state.root().join("protocols"))?;
            ensure_dir(&dir)?;
            write_new(&dir.join("protocol.json"), &bytes)?;
            let d = Declared::open(&state, &protocol)?;
            let env = d.record(&state, "declare", json!({"training_shards": d.protocol.training_shards()}))?;
            print_json(&env)
        }
        Cmd::Exclude { protocol } => {
            let _lock = state.lock()?;
            let d = Declared::open(&state, &protocol)?;
            if d.sealed() {
                return Err(invalid("the exam is sealed; exclusions are closed"));
            }
            let bytes = read_stdin(MAX_INPUT_BYTES)?;
            let (exposure, summary) = Exposure::of_shard(&bytes)?;
            drop(bytes);
            if !d.protocol.training_shards().contains(summary.shard_sha256.as_str()) {
                return Err(invalid(format!("shard {} is not a declared training shard of {protocol}", summary.shard_sha256)));
            }
            ensure_dir(&d.exclusion_dir())?;
            write_new(&d.exclusion_dir().join(format!("{}.keys", summary.shard_sha256)), &exposure.to_bytes())?;
            let env = d.record(&state, "exclude", json!({"exposure": summary}))?;
            print_json(&env)
        }
        Cmd::Seal { protocol } => {
            let _lock = state.lock()?;
            let d = Declared::open(&state, &protocol)?;
            if d.sealed() {
                return Err(invalid("already sealed"));
            }
            let excluded = d.excluded()?;
            let missing: Vec<&str> = d.protocol.training_shards().into_iter().filter(|s| !excluded.contains_key(*s)).collect();
            if !missing.is_empty() {
                return Err(invalid(format!("exclude every declared training shard first; missing {}", missing.join(", "))));
            }
            let mut set = ExposureSet::default();
            let mut summaries: Vec<ExposureSummary> = Vec::new();
            for (_, st) in d.entries()?.iter().filter(|(_, st)| st["kind"] == "exclude") {
                summaries.push(serde_json::from_value(st["exposure"].clone()).map_err(|e| invalid(e.to_string()))?);
            }
            for path in excluded.values() {
                set.add(&Exposure::from_bytes(&fs::read(path)?)?);
            }
            let seed = getrandom::u64().map_err(|e| io::Error::other(format!("operating-system randomness: {e}")))?;
            let started = Instant::now();
            let (exam, audit) = Exam::generate(&d.protocol.exam, seed, &set)?;
            let bytes = exam.to_bytes()?;
            write_new(&d.dir.join("seed.json"), &serde_json::to_vec(&json!({"seed": seed})).map_err(io::Error::other)?)?;
            write_new(&d.dir.join("exam.json"), &bytes)?;
            let counts: BTreeMap<String, usize> = exam.reasoning.iter().map(|(k, v)| (k.clone(), v.len())).collect();
            let body = json!({
                "exam": {
                    "sha256": Digest::of(&bytes).to_hex(),
                    "english_test_documents": exam.english_test.len(),
                    "agreement_pairs": exam.agreement.len(),
                    "reasoning_items_by_split": counts,
                    "longest_prompt_tokens": exam.longest_prompt(),
                },
                "audit": audit,
                "exclusions": summaries,
                "seconds": started.elapsed().as_secs_f64(),
            });
            write_new(&d.dir.join("sealed.json"), &serde_json::to_vec_pretty(&body).map_err(io::Error::other)?)?;
            let env = d.record(&state, "seal", body)?;
            print_json(&env)
        }
        Cmd::Score { protocol, role, label } => {
            custody::check_name("label", &label, 64)?;
            let _lock = state.lock()?;
            let d = Declared::open(&state, &protocol)?;
            if !d.sealed() {
                return Err(invalid("seal the exam before scoring"));
            }
            let r = d.protocol.roles.get(&role).ok_or_else(|| invalid(format!("protocol {protocol} has no role {role}")))?.clone();
            let entries = d.entries()?;
            let scores: Vec<&Value> = entries.iter().map(|(_, st)| st).filter(|st| st["kind"] == "score").collect();
            if scores.iter().filter(|st| st["role"] == role.as_str()).count() >= r.slots as usize {
                return Err(invalid(format!("role {role} has used all {} slots", r.slots)));
            }
            if scores.iter().any(|st| st["label"] == label.as_str()) {
                return Err(invalid(format!("label {label} was already scored")));
            }
            let bytes = read_stdin(MAX_INPUT_BYTES)?;
            let candidate_sha = Digest::of(&bytes).to_hex();
            if scores.iter().any(|st| st["candidate"]["sha256"] == candidate_sha.as_str()) {
                return Err(invalid("this checkpoint was already scored in this protocol"));
            }
            let loaded = load_frozen_checkpoint(&bytes)?;
            let candidate_bytes = bytes.len();
            drop(bytes);
            loaded.config.require_tokenizer_v1()?;
            let (exam, exam_sha) = d.exam()?;
            let ctx = loaded.layout.config.ctx;
            let need = exam.longest_prompt() + d.protocol.exam.max_answer_tokens;
            if need > ctx {
                return Err(invalid(format!("the candidate's context ({ctx}) is shorter than the exam needs ({need})")));
            }
            let started = Instant::now();
            let (spec, params) = (&d.protocol.exam, &loaded.params);
            let metrics: ExamMetrics = match spec.scoring {
                Scoring::Cpu => exam::score(&mut ModelScorer { layout: &loaded.layout, params }, &exam, &r.interface, spec.max_answer_tokens, threads())?,
                Scoring::Cuda => {
                    let mut device = InferEngine::new(&loaded.layout, params, 0, EVALUATION_SHARE).map_err(io::Error::from)?;
                    exam::score(&mut device, &exam, &r.interface, spec.max_answer_tokens, threads())?
                }
            };
            let body = json!({
                "exam": {"sha256": exam_sha},
                "role": role,
                "label": label,
                "candidate": {
                    "sha256": candidate_sha,
                    "bytes": candidate_bytes,
                    "parameters": loaded.layout.total,
                    "model": loaded.config.model,
                    "train_seed": loaded.config.seed,
                    "train_steps": loaded.config.steps,
                    "checkpoint_step": loaded.step,
                },
                "interface": r.interface,
                "scoring": spec.scoring,
                "declared_training_shards": r.training_shards,
                "metrics": metrics,
                "seconds": started.elapsed().as_secs_f64(),
                "limitations": [
                    "The checkpoint does not record its training data; the role's training shards are the researcher's declaration, and every declared shard was excluded from the exam.",
                ],
            });
            let env = d.record(&state, "score", body)?;
            print_json(&env)
        }
        Cmd::Decide { protocol } => {
            let _lock = state.lock()?;
            let d = Declared::open(&state, &protocol)?;
            let entries = d.entries()?;
            if entries.iter().any(|(_, st)| st["kind"] == "decision") {
                return Err(invalid("the decision was already made"));
            }
            let seal = entries.iter().find(|(_, st)| st["kind"] == "seal").ok_or_else(|| invalid("not sealed"))?;
            let mut by_role: BTreeMap<String, Vec<(String, ExamMetrics)>> = BTreeMap::new();
            let mut receipts = Vec::new();
            for (env, st) in entries.iter().filter(|(_, st)| st["kind"] == "score") {
                let role = st["role"].as_str().unwrap_or_default().to_owned();
                let label = st["label"].as_str().unwrap_or_default().to_owned();
                let metrics: ExamMetrics = serde_json::from_value(st["metrics"].clone()).map_err(|e| invalid(e.to_string()))?;
                by_role.entry(role.clone()).or_default().push((label.clone(), metrics));
                receipts.push(json!({
                    "sequence": st["sequence"],
                    "role": role,
                    "label": label,
                    "candidate_sha256": st["candidate"]["sha256"],
                    "statement_sha256": Digest::of(env.statement.as_bytes()).to_hex(),
                }));
            }
            let outcome = decide(&d.protocol, &by_role).map_err(invalid)?;
            let body = json!({"exam": seal.1["exam"], "receipts": receipts, "outcome": outcome});
            let env = d.record(&state, "decision", body)?;
            print_json(&env)
        }
        Cmd::Status { protocol } => {
            let d = Declared::open(&state, &protocol)?;
            let entries = d.entries()?;
            let mut used: BTreeMap<String, u32> = BTreeMap::new();
            for (_, st) in entries.iter().filter(|(_, st)| st["kind"] == "score") {
                *used.entry(st["role"].as_str().unwrap_or_default().to_owned()).or_default() += 1;
            }
            let slots: BTreeMap<&String, Value> = d.protocol.roles.iter().map(|(n, r)| (n, json!({"slots": r.slots, "scored": used.get(n).copied().unwrap_or(0)}))).collect();
            let seal = entries.iter().find(|(_, st)| st["kind"] == "seal").map(|(_, st)| st["exam"].clone());
            print_json(&json!({
                "protocol": {"name": protocol, "sha256": d.sha256},
                "excluded_shards": d.excluded()?.keys().collect::<Vec<_>>(),
                "sealed": seal,
                "roles": slots,
                "decided": entries.iter().any(|(_, st)| st["kind"] == "decision"),
                "statements": entries.len(),
            }))
        }
        Cmd::DeclareConversation { protocol } => conversation::declare(&state, &protocol),
        Cmd::SealConversation { protocol } => conversation::seal(&state, &protocol),
        Cmd::ScoreConversation { protocol, role, label } => conversation::score(&state, &protocol, &role, &label),
        Cmd::DecideConversation { protocol } => conversation::decide(&state, &protocol),
        Cmd::ConversationStatus { protocol } => conversation::status(&state, &protocol),
        Cmd::DeclareMemory { protocol } => memory::declare(&state, &protocol),
        Cmd::ScoreMemory { protocol } => memory::score(&state, &protocol),
        Cmd::DeclareRetention { protocol } => memory::declare_retention(&state, &protocol),
        Cmd::ScoreRetention { protocol } => memory::score_retention(&state, &protocol),
        Cmd::DeclareCatalogMemory { protocol } => memory::declare_catalog_memory(&state, &protocol),
        Cmd::ScoreCatalogMemory { protocol } => memory::score_catalog_memory(&state, &protocol),
        Cmd::DeclareCatalogRecall { protocol } => memory::declare_catalog_recall(&state, &protocol),
        Cmd::ScoreCatalogRecall { protocol } => memory::score_catalog_recall(&state, &protocol),
        Cmd::DeclareSemanticMemory { protocol } => memory::declare_semantic_memory(&state, &protocol),
        Cmd::ScoreSemanticMemory { protocol } => memory::score_semantic_memory(&state, &protocol),
        Cmd::DeclareSemanticRecall { protocol } => memory::declare_semantic_recall(&state, &protocol),
        Cmd::ScoreSemanticRecall { protocol } => memory::score_semantic_recall(&state, &protocol),
        Cmd::DeclareProcedureTransfer { protocol } => memory::declare_procedure_transfer(&state, &protocol),
        Cmd::ScoreProcedureTransfer { protocol } => memory::score_procedure_transfer(&state, &protocol),
        Cmd::DeclarePersistentRetention { protocol } => memory::declare_persistent_retention(&state, &protocol),
        Cmd::ScorePersistentRetention { protocol } => memory::score_persistent_retention(&state, &protocol),
        Cmd::Log { protocol: Some(protocol), .. } => {
            let dir = state.protocol_dir(&protocol)?;
            if dir.join("binding.json").is_file() || dir.join("memory-protocol.json").is_file() || dir.join("retention-binding.json").is_file()
                || dir.join("catalog-memory-binding.json").is_file() || dir.join("catalog-recall-binding.json").is_file() || dir.join("semantic-memory-protocol.json").is_file()
                || dir.join("semantic-recall-binding.json").is_file() || dir.join("procedure-transfer-binding.json").is_file()
                || dir.join("persistent-retention-binding.json").is_file() {
                log::print_log(&dir.join("log.jsonl"))
            } else {
                log::print_log(&Declared::open(&state, &protocol)?.log_path())
            }
        }
        Cmd::Log { pool: Some(pool), .. } => pools::pool_log(&state, &pool),
        Cmd::Log { .. } => Err(invalid("name a protocol or a pool")),
        Cmd::Holdout { name, pool, articles_per_million, dialogues_per_million } => {
            pools::holdout(&state, &name, pool, Rates { articles_per_million, dialogues_per_million })
        }
        Cmd::HeldoutKeys { name } => pools::heldout_keys(&state, &name),
        Cmd::CheckPool { name, train } => pools::check_pool(&state, &name, train),
        Cmd::Verify { .. } | Cmd::ConversationVersion => unreachable!("handled before opening state"),
    }
}
