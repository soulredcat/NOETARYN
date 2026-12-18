// SPDX-License-Identifier: Apache-2.0
//! Byte-level tokenizer v1: every UTF-8 byte is a token (0-255) and token 256
//! marks the beginning of a document. No vocabulary is learned, so the
//! tokenizer is fixed, lossless and identical for every experiment; its
//! identity is the SHA-256 of its canonical specification. Readers of v1
//! token shards compare that identity and refuse every other tokenizer.

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::Serialize;

pub const VOCAB_SIZE: usize = 257;
pub const BOS: u32 = 256;

#[derive(Debug, Serialize)]
struct Spec {
    format: &'static str,
    format_version: u32,
    kind: &'static str,
    vocab_size: usize,
    bos: u32,
    normalization: &'static str,
}

const SPEC: Spec = Spec {
    format: "noetaryn.tokenizer",
    format_version: 1,
    kind: "bytes",
    vocab_size: VOCAB_SIZE,
    bos: BOS,
    normalization: "none: raw UTF-8 bytes",
};

/// Canonical JSON specification (stored in the object store).
pub fn spec_bytes() -> Vec<u8> {
    canonical::to_canonical_vec(&SPEC).expect("static tokenizer spec is canonical")
}

pub fn digest() -> Digest {
    Digest::of(&spec_bytes())
}

/// `[BOS, bytes...]`
pub fn encode_document(text: &str) -> Vec<u32> {
    std::iter::once(BOS).chain(text.bytes().map(u32::from)).collect()
}

pub fn encode(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

/// Bytes of non-special tokens, lossily decoded.
pub fn decode(tokens: &[u32]) -> String {
    let bytes: Vec<u8> = tokens.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_and_pinned() {
        let doc = "The cats near the river sleep.";
        let t = encode_document(doc);
        assert_eq!(t[0], BOS);
        assert_eq!(decode(&t), doc);
        assert_eq!(digest(), Digest::of(&spec_bytes()));
        assert!(String::from_utf8(spec_bytes()).unwrap().starts_with(r#"{"bos":256,"format":"noetaryn.tokenizer""#));
    }
}
