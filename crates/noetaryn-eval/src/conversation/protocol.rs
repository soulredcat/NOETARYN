// SPDX-License-Identifier: Apache-2.0
//! The conversation protocol and the verified manifests and tokenizer that
//! bind it to a previously checked training pool.

use std::collections::BTreeMap;
use std::io;

use noetaryn_learn::corpus::tokens::TOKENS_FORMAT;
use noetaryn_learn::model::ModelConfig;
use noetaryn_store::{Digest, Manifest, ManifestKind};
use noetaryn_tokenizer::bpe::Bpe;
use serde::{Deserialize, Serialize};

use crate::custody::{check_name, invalid};
use crate::protocol::{validate_rules, MetricKind, Rule, MAX_SLOTS};

const FORMAT: &str = "noetaryn.conversation-protocol";
const MAX_ANSWER_TOKENS: usize = 256;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationProtocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub pool: String,
    pub training_pool: Digest,
    pub token_manifest: Digest,
    pub tokenizer_manifest: Digest,
    pub tokenizer: Digest,
    pub valid_per_million: u32,
    /// A digest of the private questions prepared by the examiner.
    pub questions_sha256: Digest,
    pub max_answer_tokens: usize,
    pub roles: BTreeMap<String, ConversationRole>,
    pub rules: Vec<Rule>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationRole {
    pub slots: u32,
    pub model: ModelConfig,
    pub training_steps: u64,
    /// A dialogue-tuned role names its base role in the same protocol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_role: Option<String>,
}

impl ConversationProtocol {
    pub fn slots(&self) -> BTreeMap<String, u32> {
        self.roles.iter().map(|(name, role)| (name.clone(), role.slots)).collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        let name = |kind, value, max| check_name(kind, value, max).map_err(|e| e.to_string());
        name("protocol", &self.name, 64)?;
        name("pool", &self.pool, 64)?;
        if self.format != FORMAT || self.format_version != 1 || self.roles.is_empty() {
            return Err(format!("expected {FORMAT} version 1 and at least one role"));
        }
        if !(1..1_000_000).contains(&self.valid_per_million) {
            return Err("validation split rate must be 1..999999".into());
        }
        if !(1..=MAX_ANSWER_TOKENS).contains(&self.max_answer_tokens) {
            return Err(format!("max_answer_tokens must be 1..={MAX_ANSWER_TOKENS}"));
        }
        for (n, role) in &self.roles {
            name("role", n, 32)?;
            role.model.validate()?;
            if role.model.vocab <= noetaryn_tokenizer::bpe::END_OF_TURN as usize || !role.model.steps.is_shared()
                || role.model.ctx <= self.max_answer_tokens || !(1..=MAX_SLOTS).contains(&role.slots) || role.training_steps == 0
            {
                return Err(format!("role {n}: invalid model, slots, context or training steps"));
            }
            if let Some(base) = &role.base_role {
                let base = self.roles.get(base).ok_or_else(|| format!("role {n}: unknown base role"))?;
                if base.base_role.is_some() || base.model != role.model {
                    return Err(format!("role {n}: the base must be a base-training role of the same shape"));
                }
            }
        }
        validate_rules(&self.slots(), &self.rules, |path| match path {
            "articles.bits_per_byte" | "dialogue.bits_per_byte" => Ok(MetricKind::LowerIsBetter),
            "factual" | "format" | "abstention" => Ok(MetricKind::Proportion),
            _ => Err(format!("{path} is not a conversation metric")),
        })
    }
}

/// Private registration input. The manifests and tokenizer parts are
/// transferred as their exact stored bytes, never trusted paths.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationBinding {
    pub protocol: ConversationProtocol,
    pub token_manifest_json: String,
    pub tokenizer_manifest_json: String,
    pub tokenizer_spec_json: String,
    pub merges: Vec<u8>,
}

impl ConversationBinding {
    pub fn validate(&self) -> io::Result<Bpe> {
        let p = &self.protocol;
        p.validate().map_err(invalid)?;
        let tokens = Manifest::decode_verified(self.token_manifest_json.as_bytes(), &p.token_manifest).map_err(io::Error::other)?;
        let tokenizer = Manifest::decode_verified(self.tokenizer_manifest_json.as_bytes(), &p.tokenizer_manifest).map_err(io::Error::other)?;
        let identity = p.tokenizer.to_hex();
        if tokens.kind != ManifestKind::Tokens || tokens.attributes.get("format").map(String::as_str) != Some(TOKENS_FORMAT)
            || tokens.attributes.get("tokenizer") != Some(&identity) || tokens.parent_digests.len() != 2
            || !tokens.parent_digests.contains(&p.training_pool) || !tokens.parent_digests.contains(&p.tokenizer_manifest)
        {
            return Err(invalid("token manifest does not bind the declared training pool and tokenizer"));
        }
        if tokenizer.kind != ManifestKind::Tokenizer || tokenizer.attributes.get("tokenizer") != Some(&identity)
            || tokenizer.parent_digests.as_slice() != [p.training_pool] || tokenizer.object_references.len() != 2
        {
            return Err(invalid("invalid tokenizer manifest"));
        }
        for (role, bytes) in [("spec", self.tokenizer_spec_json.as_bytes()), ("merges", self.merges.as_slice())] {
            let digest = Digest::of(bytes);
            if !tokenizer.object_references.iter().any(|r| r.role == role && r.sha256 == digest && r.bytes == bytes.len() as u64) {
                return Err(invalid("tokenizer part differs from its manifest"));
            }
        }
        let bpe = Bpe::load(self.tokenizer_spec_json.as_bytes(), &self.merges).map_err(io::Error::other)?;
        if bpe.digest() != p.tokenizer || p.roles.values().any(|r| r.model.vocab != bpe.vocab_size() as usize) {
            return Err(invalid("tokenizer identity or role vocabulary differs from the declared tokenizer"));
        }
        Ok(bpe)
    }
}
