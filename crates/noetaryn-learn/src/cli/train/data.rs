// SPDX-License-Identifier: Apache-2.0
//! The data of a training run: a synthetic dataset (tokenizer v1) or the
//! selected branches of a published token manifest (tokenizer v2) whose
//! catalog admission is checked first, as one stream or as the branches of
//! a mixture.

use std::io;
use std::path::Path;

use noetaryn_catalog::{Catalog, ConnectionSpec};
use noetaryn_learn::corpus::{dataset, gate_data, tokenizer, tokens};
use noetaryn_learn::evaluation::scoring::TokenDocs;
use noetaryn_learn::training::mixture::Branch;
use noetaryn_learn::training::{CorpusInput, TokenStream};
use noetaryn_store::formats::tree::Selection;
use noetaryn_store::{Digest, LocalCas};
use serde_json::{json, Value};

/// The data of a run and what its run record says about it.
pub(super) struct Data {
    pub(super) stream: TokenStream,
    pub(super) valid: TokenDocs,
    /// The whole manifest's stream and validation documents, for a tuning
    /// run that replays general language.
    pub(super) replay: Option<(TokenStream, TokenDocs)>,
    pub(super) documents: usize,
    pub(super) vocab: usize,
    pub(super) tokenizer: Option<Digest>,
    pub(super) record: Value,
}

pub(super) fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// A synthetic dataset: G1's (`dataset.json`) or a stage 7 gate's
/// (`gate.json`), whose directories hold the same training files.
pub(super) fn synthetic(dir: &Path, control: bool, seed: u64) -> io::Result<Data> {
    let (files, generator) = if dir.join("gate.json").exists() {
        let record = gate_data::open(dir)?;
        (record.files, record.generator_version)
    } else {
        let record = dataset::open(dir, "dataset.json")?;
        (record.files, record.generator_version)
    };
    let shard_name = if control { "control-train.ntks" } else { "train.ntks" };
    let docs = dataset::read_shard_documents(&dir.join(shard_name))?;
    Ok(Data {
        documents: docs.len(),
        stream: TokenStream::pack(docs, seed),
        valid: TokenDocs::bytes_v1(&dataset::read_lines(&dir.join("english-valid.txt"))?),
        replay: None,
        vocab: tokenizer::VOCAB_SIZE,
        tokenizer: None,
        record: json!({
            "training_shard": shard_name,
            "training_shard_sha256": files.get(shard_name).map(|f| f.sha256.clone()),
            "dataset_generator": generator,
        }),
    })
}

/// Validate the live catalog before reading training shards. Tokenized
/// bytes are immutable, but a source's current rights may be withdrawn.
pub(crate) fn require_corpus_admission(manifest: &Digest) -> io::Result<()> {
    let spec = ConnectionSpec::from_env().map_err(io::Error::other)?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let admitted = runtime.block_on(async {
        Catalog::open(&spec).await?.manifest_admitted(manifest).await
    }).map_err(io::Error::other)?;
    if !admitted {
        return Err(invalid("token manifest or its data lineage is not currently admitted in the catalog"));
    }
    Ok(())
}

/// The token input of a run: a resumed run's own, which its arguments
/// may repeat but not change, or a new run's from its arguments.
pub(super) fn corpus_input(pinned: Option<&CorpusInput>, tokens: Option<Digest>, select: &[String], valid_per_million: u32) -> io::Result<Option<CorpusInput>> {
    let selection = Selection::parse(select).map_err(|e| invalid(&e.to_string()))?;
    match pinned {
        Some(p) if tokens != Some(p.token_manifest) => Err(invalid("use the run's own token manifest")),
        Some(p) if !select.is_empty() && selection != p.selection => Err(invalid("use the run's own branch selection")),
        Some(p) => Ok(Some(p.clone())),
        None => Ok(tokens.map(|token_manifest| CorpusInput { token_manifest, selection, valid_per_million })),
    }
}

pub(super) fn corpus(cas: &Path, input: &CorpusInput, seed: u64, threads: usize, assistant_only: bool, replay: bool) -> io::Result<Data> {
    let (manifest, selection, valid_per_million) = (&input.token_manifest, &input.selection, input.valid_per_million);
    require_corpus_admission(manifest)?;
    let cas = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let c = if assistant_only {
        tokens::load_dialogue(&cas, manifest, selection, valid_per_million, seed, threads)?
    } else {
        tokens::load(&cas, manifest, selection, valid_per_million, seed, threads)?
    };
    let replay = replay.then(|| tokens::load(&cas, manifest, selection, valid_per_million, seed, threads)).transpose()?.map(|g| (g.train, g.valid));
    let identity = c.tokenizer.digest();
    Ok(Data {
        record: json!({
            "token_manifest": manifest.to_hex(),
            "tokenizer": identity.to_hex(),
            "branches": c.branches,
            "valid_per_million": valid_per_million,
            "valid_documents": c.valid.docs.len(),
            "valid_bytes": c.valid.bytes,
            "replay_stream_tokens": replay.as_ref().map(|(s, _)| s.len()),
            "replay_valid_documents": replay.as_ref().map(|(_, v)| v.docs.len()),
        }),
        replay,
        stream: c.train,
        valid: c.valid,
        documents: c.train_documents,
        vocab: c.tokenizer.vocab_size() as usize,
        tokenizer: Some(identity),
    })
}

/// The branches of a mixed run and what its run record says about them.
pub(super) struct MixedData {
    pub(super) branches: Vec<Branch>,
    pub(super) vocab: usize,
    pub(super) tokenizer: Digest,
    pub(super) record: Value,
}

/// The branches of the token input of a mixed run, cut at the facets `by`.
pub(super) fn mixed_corpus(cas: &Path, input: &CorpusInput, by: &[String], seed: u64, threads: usize) -> io::Result<MixedData> {
    require_corpus_admission(&input.token_manifest)?;
    let cas = LocalCas::open(cas, Default::default()).map_err(io::Error::other)?;
    let c = tokens::load_branches(&cas, &input.token_manifest, &input.selection, by, input.valid_per_million, seed, threads)?;
    let identity = c.tokenizer.digest();
    let described: Vec<Value> = c.branches.iter().map(|b| json!({
        "name": b.name, "documents": b.documents, "stream_tokens": b.train.len(), "valid_documents": b.valid.docs.len(), "valid_bytes": b.valid.bytes,
    })).collect();
    Ok(MixedData {
        record: json!({
            "token_manifest": input.token_manifest.to_hex(),
            "tokenizer": identity.to_hex(),
            "branches": c.selected,
            "valid_per_million": input.valid_per_million,
            "mixture_branches": described,
        }),
        vocab: c.tokenizer.vocab_size() as usize,
        tokenizer: identity,
        branches: c.branches,
    })
}
