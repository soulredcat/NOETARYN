// SPDX-License-Identifier: Apache-2.0
//! The record format of a normalized pool: one JSON document per line,
//! packed into shards whose role is "articles" or "dialogues". A document's
//! content identity is the SHA-256 of its body's JSON, so turn boundaries
//! are part of it. Its identity in a pool is its source and key.

use std::borrow::Cow;

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

/// Errors of this crate.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Shard roles that hold documents; other leaves of a pool (exclusion
/// ledgers) hold no text.
pub const DOCUMENT_ROLES: [&str; 2] = ["articles", "dialogues"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Body {
    Article { text: String },
    Dialogue { turns: Vec<Turn> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    pub role: String,
    pub text: String,
}

impl Body {
    /// The texts of the document in order: an article, or every turn.
    pub fn texts(&self) -> Vec<&str> {
        match self {
            Self::Article { text } => vec![text],
            Self::Dialogue { turns } => turns.iter().map(|t| t.text.as_str()).collect(),
        }
    }

    /// The text quality checks and near-duplicate detection read: an
    /// article, or the turns joined by newlines.
    pub fn text(&self) -> Cow<'_, str> {
        match self {
            Self::Article { text } => Cow::Borrowed(text),
            Self::Dialogue { .. } => Cow::Owned(self.texts().join("\n")),
        }
    }

    pub fn is_dialogue(&self) -> bool {
        matches!(self, Self::Dialogue { .. })
    }

    /// Content identity: the SHA-256 of the body's JSON.
    pub fn digest(&self) -> Digest {
        Digest::of(&serde_json::to_vec(self).expect("a body holds only strings and lists"))
    }
}

/// One retained document of a normalized pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Document {
    pub source_sha256: Digest,
    pub key: String,
    pub content_sha256: Digest,
    pub body: Body,
}

impl Document {
    /// The documents of one shard, in order.
    pub fn parse_shard(bytes: &[u8]) -> Result<Vec<Self>> {
        bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()).map(|l| Ok(serde_json::from_slice(l)?)).collect()
    }

    /// The document's identity in a pool: its source and its key there.
    pub fn id(&self) -> String {
        format!("{}/{}", self.source_sha256, self.key)
    }

    /// Fails unless the recorded content identity is the body's.
    pub fn verify(&self) -> Result<()> {
        if self.body.digest() != self.content_sha256 {
            return Err(format!("document {} does not match its content identity", self.id()).into());
        }
        Ok(())
    }
}
