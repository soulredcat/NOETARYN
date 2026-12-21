// SPDX-License-Identifier: Apache-2.0
//! Versioned messages addressed to a cognitive component. Routing is explicit;
//! learned selection of destinations is a separate research question.

use std::borrow::Cow;
use std::io;

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

pub const LANGUAGE_COMPONENT: &str = "language";
const FORMAT: &str = "noetaryn.cognitive-message";
const VERSION: u32 = 1;

/// The supported lossless input representations. Token IDs are meaningful
/// only with the exact tokenizer that produced them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Representation<'a> {
    Text { #[serde(borrow)] text: Cow<'a, str> },
    BpeTokens { tokenizer: Digest, #[serde(borrow)] ids: Cow<'a, [u32]> },
    Concept { identity: Digest },
}

/// A message carries its explicit destination and representation across a
/// component boundary. It confers no execution or storage authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveMessage<'a> {
    #[serde(borrow)]
    format: Cow<'a, str>,
    format_version: u32,
    #[serde(borrow)]
    destination: Cow<'a, str>,
    #[serde(borrow)]
    representation: Representation<'a>,
}

fn valid_component(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty() && bytes.len() <= 64 && bytes[0].is_ascii_lowercase()
        && bytes.iter().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl<'a> CognitiveMessage<'a> {
    pub fn new(destination: &'a str, representation: Representation<'a>) -> io::Result<Self> {
        if !valid_component(destination) {
            return Err(invalid("invalid cognitive component identity"));
        }
        Ok(Self { format: Cow::Borrowed(FORMAT), format_version: VERSION,
            destination: Cow::Borrowed(destination), representation })
    }

    /// The receiving component checks the message's version and destination
    /// before using its representation. Unknown or misrouted input is refused.
    pub fn route(self, receiver: &str) -> io::Result<Representation<'a>> {
        if self.format != FORMAT || self.format_version != VERSION {
            return Err(invalid("unsupported cognitive message format"));
        }
        if !valid_component(receiver) || self.destination != receiver {
            return Err(invalid("message destination does not match the receiving component"));
        }
        Ok(self.representation)
    }
}
