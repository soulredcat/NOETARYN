// SPDX-License-Identifier: Apache-2.0
//! SHA-256 logical identity of exact uncompressed bytes.

use std::fmt;
use std::io::{self, Read};
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest as _, Sha256};

/// SHA-256 digest of exact logical bytes. Text form is exactly 64 lowercase hex
/// characters, which also makes it safe to embed in storage paths.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Digest([u8; 32]);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DigestParseError {
    #[error("digest must be exactly 64 characters, got {0}")]
    Length(usize),
    #[error("digest must be lowercase hexadecimal")]
    NotLowerHex,
}

const HEX: &[u8; 16] = b"0123456789abcdef";

impl Digest {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Digest of an in-memory byte slice.
    pub fn of(bytes: &[u8]) -> Self {
        let mut hasher = StreamHasher::new();
        hasher.update(bytes);
        hasher.finish().0
    }

    /// Strict parser: exactly 64 lowercase hex characters, nothing else.
    pub fn parse_hex(text: &str) -> Result<Self, DigestParseError> {
        let raw = text.as_bytes();
        if raw.len() != 64 {
            return Err(DigestParseError::Length(raw.len()));
        }
        let mut out = [0u8; 32];
        for (i, &[high, low]) in raw.as_chunks::<2>().0.iter().enumerate() {
            out[i] = (nibble(high)? << 4) | nibble(low)?;
        }
        Ok(Self(out))
    }

    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Streams `reader` to EOF, returning its digest and length.
    pub fn of_reader(reader: &mut dyn Read, buffer_bytes: usize) -> io::Result<(Self, u64)> {
        let mut hasher = StreamHasher::new();
        let mut buf = vec![0u8; buffer_bytes.max(4096)];
        loop {
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            hasher.update(&buf[..n]);
        }
        Ok(hasher.finish())
    }
}

fn nibble(c: u8) -> Result<u8, DigestParseError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        _ => Err(DigestParseError::NotLowerHex),
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({})", self.to_hex())
    }
}

impl FromStr for Digest {
    type Err = DigestParseError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_hex(s)
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        Self::parse_hex(&text).map_err(serde::de::Error::custom)
    }
}

/// Incremental SHA-256 with a byte counter.
#[derive(Clone)]
pub struct StreamHasher {
    inner: Sha256,
    bytes: u64,
}

impl fmt::Debug for StreamHasher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamHasher").field("bytes", &self.bytes).finish()
    }
}

impl Default for StreamHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamHasher {
    pub fn new() -> Self {
        Self { inner: Sha256::new(), bytes: 0 }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
        self.bytes += data.len() as u64;
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn finish(self) -> (Digest, u64) {
        let out = self.inner.finalize();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&out);
        (Digest(bytes), self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // FIPS 180-2 / NIST CSRC example vectors.
    #[test]
    fn nist_vectors() {
        assert_eq!(
            Digest::of(b"").to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            Digest::of(b"abc").to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            Digest::of(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        let mut streamed = StreamHasher::new();
        for chunk in million_a.chunks(7919) {
            streamed.update(chunk);
        }
        let (d, n) = streamed.finish();
        assert_eq!(n, 1_000_000);
        assert_eq!(d, Digest::of(&million_a));
        assert_eq!(
            d.to_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn strict_hex_round_trip() {
        let d = Digest::of(b"noetaryn");
        assert_eq!(Digest::parse_hex(&d.to_hex()).unwrap(), d);
        let upper = d.to_hex().to_uppercase();
        assert_eq!(Digest::parse_hex(&upper), Err(DigestParseError::NotLowerHex));
        for bad in ["", "../../etc/passwd", &"0".repeat(63), &"0".repeat(65), &format!("{}/", "a".repeat(63))] {
            assert!(Digest::parse_hex(bad).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn serde_uses_hex() {
        let d = Digest::of(b"x");
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(json, format!("\"{}\"", d.to_hex()));
        assert_eq!(serde_json::from_str::<Digest>(&json).unwrap(), d);
        assert!(serde_json::from_str::<Digest>("\"ABC\"").is_err());
    }
}
