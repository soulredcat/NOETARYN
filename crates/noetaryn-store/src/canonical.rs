// SPDX-License-Identifier: Apache-2.0
//! RFC 8785 JSON Canonicalization Scheme (JCS), restricted to the subset that
//! NOETARYN manifests use: ASCII object keys, unsigned integers no larger than
//! 2^53 - 1, strings, booleans, null, arrays and objects. Floating point numbers
//! are rejected, so the number serialization of RFC 8785 reduces to plain
//! decimal integers. String escaping is delegated to `serde_json`, whose output
//! matches the ECMAScript `JSON.stringify` rules that RFC 8785 adopts.
//!
//! Identity is always the SHA-256 of the exact stored bytes. Decoding verifies
//! that the input is already canonical (decode, re-encode, compare bytes), which
//! also rejects whitespace, unsorted keys and duplicate keys.

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

/// Largest integer that RFC 8785 can represent exactly (IEEE 754 double).
pub const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

#[derive(Debug, thiserror::Error)]
pub enum CanonicalError {
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("only unsigned integers up to 2^53-1 are allowed in canonical documents")]
    UnsupportedNumber,
    #[error("object keys must be ASCII")]
    NonAsciiKey,
    #[error("document is not in canonical form")]
    NotCanonical,
}

/// Serializes `value` to canonical bytes.
pub fn to_canonical_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, CanonicalError> {
    let tree = serde_json::to_value(value)?;
    let mut out = Vec::with_capacity(512);
    emit(&tree, &mut out)?;
    Ok(out)
}

/// Parses canonical bytes; rejects any input that is not byte-identical to its
/// own canonical re-encoding.
pub fn from_canonical_slice<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CanonicalError> {
    let tree: Value = serde_json::from_slice(bytes)?;
    let mut again = Vec::with_capacity(bytes.len());
    emit(&tree, &mut again)?;
    if again != bytes {
        return Err(CanonicalError::NotCanonical);
    }
    Ok(serde_json::from_value(tree)?)
}

fn emit(v: &Value, out: &mut Vec<u8>) -> Result<(), CanonicalError> {
    match v {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number(n) => {
            let u = n.as_u64().ok_or(CanonicalError::UnsupportedNumber)?;
            if u > MAX_SAFE_INTEGER {
                return Err(CanonicalError::UnsupportedNumber);
            }
            out.extend_from_slice(u.to_string().as_bytes());
        }
        Value::String(s) => serde_json::to_writer(&mut *out, s)?,
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                emit(item, out)?;
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            if keys.iter().any(|k| !k.is_ascii()) {
                return Err(CanonicalError::NonAsciiKey);
            }
            // For ASCII keys, byte order equals the UTF-16 code unit order of RFC 8785.
            keys.sort_unstable();
            out.push(b'{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                serde_json::to_writer(&mut *out, key)?;
                out.push(b':');
                emit(&map[key], out)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn sorts_keys_and_strips_whitespace() {
        let v: Value = serde_json::from_str(r#"{ "b": 1, "a": [true, null, "x"] }"#).unwrap();
        assert_eq!(to_canonical_vec(&v).unwrap(), br#"{"a":[true,null,"x"],"b":1}"#);
    }

    #[test]
    fn string_escaping_matches_rfc8785() {
        // RFC 8785 section 3.2.2.2: short escapes for \b \f \n \r \t, \u00xx
        // (lowercase) for other controls, everything else literal UTF-8.
        let s = "\u{0}\u{8}\u{c}\n\r\t\"\\\u{1f}\u{7f}é€😀\u{2028}";
        let got = to_canonical_vec(&s).unwrap();
        let want = "\"\\u0000\\b\\f\\n\\r\\t\\\"\\\\\\u001f\u{7f}é€😀\u{2028}\"";
        assert_eq!(String::from_utf8(got).unwrap(), want);
    }

    #[test]
    fn rejects_unsupported_numbers() {
        for bad in ["1.5", "-1", "1e3", "9007199254740992"] {
            let v: Value = serde_json::from_str(bad).unwrap();
            assert!(matches!(to_canonical_vec(&v), Err(CanonicalError::UnsupportedNumber)), "{bad}");
        }
        assert!(to_canonical_vec(&MAX_SAFE_INTEGER).is_ok());
    }

    #[test]
    fn decode_rejects_non_canonical_inputs() {
        let ok = br#"{"a":1,"b":"x"}"#;
        let m: BTreeMap<String, Value> = from_canonical_slice(ok).unwrap();
        assert_eq!(m.len(), 2);
        for bad in [
            &br#"{"b":"x","a":1}"#[..],   // unsorted keys
            br#"{"a":1, "b":"x"}"#,       // whitespace
            br#"{"a":1,"a":1,"b":"x"}"#,  // duplicate key
            br#"{"a":1.0,"b":"x"}"#,      // float
            br#"{"a":1,"b":"\u0078"}"#, // needless escape
            b"{\"a\":1,\"b\":\"x\"}\n",   // trailing newline
        ] {
            assert!(from_canonical_slice::<Value>(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn rejects_non_ascii_keys() {
        let mut m = BTreeMap::new();
        m.insert("é".to_string(), 1u32);
        assert!(matches!(to_canonical_vec(&m), Err(CanonicalError::NonAsciiKey)));
    }
}
