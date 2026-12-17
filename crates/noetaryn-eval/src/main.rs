// SPDX-License-Identifier: Apache-2.0
//! `noetaryn-evaluator`: the independent evaluator's command line.
//!
//! Every command except `verify` runs as the evaluator account, normally
//! through the privilege rule installed by `tools/evaluator_install.sh`:
//! `sudo -u noetaryn-eval /usr/local/libexec/noetaryn/noetaryn-evaluator ...`.
//! Inputs arrive on standard input; outputs are signed statements on
//! standard output. No command prints exam items, seeds or the key.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use noetaryn_eval::custody::{self, append_line, ensure_dir, invalid, utc_now, write_new, State};
use noetaryn_eval::exam::{self, Exam, ExamMetrics, Exposure, ExposureSet, ExposureSummary};
use noetaryn_eval::protocol::{decide, Protocol};
use noetaryn_eval::sign::{self, Envelope};
use noetaryn_learn::eval::ModelScorer;
use noetaryn_learn::train::load_checkpoint;
use noetaryn_store::Digest;
use serde_json::{json, Value};

const STATEMENT_FORMAT: &str = "noetaryn.evaluator-statement";
const PROTOCOL_VERSION: &str = concat!("noetaryn-evaluator/", env!("CARGO_PKG_VERSION"));
const MAX_PROTOCOL_BYTES: u64 = 1 << 20;
const MAX_INPUT_BYTES: u64 = 1 << 40;

#[derive(Parser, Debug)]
#[command(name = "noetaryn-evaluator", version, about = "Independent evaluator: hidden exams, signed scores and decisions")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Create the signing key (once); print the allowed-signers line.
    Init,
    /// Print the allowed-signers line of the evaluator's key.
    PublicKey,
    /// Declare a protocol (JSON on standard input). It can never change.
    Declare {
        #[arg(long)]
        protocol: String,
    },
    /// Exclude a training token shard (on standard input) from the exam.
    Exclude {
        #[arg(long)]
        protocol: String,
    },
    /// Generate the hidden exam from a fresh random seed and seal it.
    Seal {
        #[arg(long)]
        protocol: String,
    },
    /// Score a frozen checkpoint (safetensors on standard input) under a role.
    Score {
        #[arg(long)]
        protocol: String,
        #[arg(long)]
        role: String,
        /// Researcher's name for the candidate (a-z, 0-9, '-', '_').
        #[arg(long)]
        label: String,
    },
    /// Apply the declared rules once every slot is scored.
    Decide {
        #[arg(long)]
        protocol: String,
    },
    /// Counts and digests of a protocol (no exam content).
    Status {
        #[arg(long)]
        protocol: String,
    },
    /// Every signed statement of a protocol, one per line.
    Log {
        #[arg(long)]
        protocol: String,
    },
    /// Check signed statements against an allowed-signers file (needs no
    /// evaluator state; any account can run it).
    Verify {
        #[arg(long)]
        allowed_signers: PathBuf,
        files: Vec<PathBuf>,
    },
}

fn main() -> ExitCode {
    custody::restrict_umask();
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("noetaryn-evaluator: {e}");
            ExitCode::FAILURE
        }
    }
}

fn read_stdin(limit: u64) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    io::stdin().lock().take(limit + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return Err(invalid(format!("standard input exceeds {limit} bytes")));
    }
    if buf.is_empty() {
        return Err(invalid("nothing on standard input"));
    }
    Ok(buf)
}

fn print_json(v: &impl serde::Serialize) -> io::Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, v).map_err(io::Error::other)?;
    out.write_all(b"\n")
}

fn binary_sha256() -> io::Result<String> {
    let (d, _) = Digest::of_reader(&mut fs::File::open("/proc/self/exe")?, 1 << 20)?;
    Ok(d.to_hex())
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// A declared protocol in the state directory.
struct Declared {
    dir: PathBuf,
    protocol: Protocol,
    sha256: String,
}

impl Declared {
    fn open(state: &State, name: &str) -> io::Result<Self> {
        let dir = state.protocol_dir(name)?;
        let bytes = fs::read(dir.join("protocol.json")).map_err(|e| io::Error::new(e.kind(), format!("protocol {name} is not declared")))?;
        let protocol: Protocol = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        Ok(Self { dir, protocol, sha256: Digest::of(&bytes).to_hex() })
    }

    fn log_path(&self) -> PathBuf {
        self.dir.join("log.jsonl")
    }

    fn sealed(&self) -> bool {
        self.dir.join("sealed.json").exists()
    }

    fn entries(&self) -> io::Result<Vec<(Envelope, Value)>> {
        let text = match fs::read_to_string(self.log_path()) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e),
        };
        text.lines()
            .map(|line| {
                let env: Envelope = serde_json::from_str(line).map_err(|e| invalid(format!("corrupt log: {e}")))?;
                let statement: Value = serde_json::from_str(&env.statement).map_err(|e| invalid(format!("corrupt log: {e}")))?;
                Ok((env, statement))
            })
            .collect()
    }

    /// Signs `body` as the next statement of the protocol, appends it to the
    /// log and returns the envelope.
    fn record(&self, state: &State, kind: &str, body: Value) -> io::Result<Envelope> {
        let sequence = self.entries()?.len() + 1;
        let mut statement = json!({
            "format": STATEMENT_FORMAT,
            "format_version": 1,
            "kind": kind,
            "sequence": sequence,
            "issued_utc": utc_now(),
            "evaluator": {
                "principal": sign::PRINCIPAL,
                "allowed_signers": sign::allowed_signers_line(&state.key_path())?,
                "binary_sha256": binary_sha256()?,
                "version": PROTOCOL_VERSION,
            },
            "protocol": {"name": self.protocol.name, "sha256": self.sha256},
        });
        if let (Value::Object(target), Value::Object(extra)) = (&mut statement, body) {
            target.extend(extra);
        }
        let text = serde_json::to_string_pretty(&statement).map_err(io::Error::other)?;
        let env = sign::sign(&state.key_path(), &text)?;
        append_line(&self.log_path(), &serde_json::to_string(&env).map_err(io::Error::other)?)?;
        Ok(env)
    }

    fn exclusion_dir(&self) -> PathBuf {
        self.dir.join("exclusions")
    }

    fn excluded(&self) -> io::Result<BTreeMap<String, PathBuf>> {
        let mut out = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(self.exclusion_dir()) {
            for e in entries {
                let path = e?.path();
                if let Some(sha) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".keys")) {
                    out.insert(sha.to_owned(), path);
                }
            }
        }
        Ok(out)
    }

    fn exam(&self) -> io::Result<(Exam, String)> {
        let bytes = fs::read(self.dir.join("exam.json"))?;
        let exam: Exam = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        Ok((exam, Digest::of(&bytes).to_hex()))
    }
}

fn run(cli: Cli) -> io::Result<()> {
    if let Cmd::Verify { allowed_signers, files } = &cli.cmd {
        return verify(allowed_signers, files);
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
            let loaded = load_checkpoint(&bytes)?;
            let (exam, exam_sha) = d.exam()?;
            let ctx = loaded.layout.config.ctx;
            let need = exam.longest_prompt() + d.protocol.exam.max_answer_tokens;
            if need > ctx {
                return Err(invalid(format!("the candidate's context ({ctx}) is shorter than the exam needs ({need})")));
            }
            let started = Instant::now();
            let scorer = ModelScorer { layout: &loaded.layout, params: &loaded.state.params };
            let metrics: ExamMetrics = exam::score(&scorer, &exam, &r.interface, d.protocol.exam.max_answer_tokens, threads());
            let body = json!({
                "exam": {"sha256": exam_sha},
                "role": role,
                "label": label,
                "candidate": {
                    "sha256": candidate_sha,
                    "bytes": bytes.len(),
                    "parameters": loaded.layout.total,
                    "model": loaded.config.model,
                    "train_seed": loaded.config.seed,
                    "train_steps": loaded.config.steps,
                    "checkpoint_step": loaded.state.step,
                },
                "interface": r.interface,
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
        Cmd::Log { protocol } => {
            let d = Declared::open(&state, &protocol)?;
            let mut out = io::stdout().lock();
            for (env, _) in d.entries()? {
                serde_json::to_writer(&mut out, &env).map_err(io::Error::other)?;
                out.write_all(b"\n")?;
            }
            Ok(())
        }
        Cmd::Verify { .. } => unreachable!("handled before opening state"),
    }
}

/// Verifies files holding one envelope (pretty JSON) or one envelope per line.
fn verify(allowed_signers: &std::path::Path, files: &[PathBuf]) -> io::Result<()> {
    if files.is_empty() {
        return Err(invalid("name at least one file"));
    }
    let mut results = Vec::new();
    for file in files {
        let text = fs::read_to_string(file)?;
        let envelopes: Vec<Envelope> = match serde_json::from_str::<Envelope>(&text) {
            Ok(env) => vec![env],
            Err(_) => text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).map_err(|e| invalid(format!("{}: {e}", file.display()))))
                .collect::<io::Result<_>>()?,
        };
        for env in envelopes {
            let st = sign::verify(allowed_signers, &env)?;
            results.push(json!({
                "file": file,
                "kind": st["kind"],
                "protocol": st["protocol"],
                "sequence": st["sequence"],
                "role": st.get("role"),
                "label": st.get("label"),
                "verified": true,
            }));
        }
    }
    print_json(&results)
}
