// SPDX-License-Identifier: Apache-2.0
//! Safetensors container, the storage contract's checkpoint weight format:
//! an 8-byte little-endian header length, a JSON header, then raw
//! little-endian tensor bytes. Implemented from the public format
//! specification (no external library). Output is byte-for-byte
//! deterministic: the header is canonical JSON (sorted keys) padded with
//! spaces to an 8-byte boundary, and tensors are laid out contiguously in name
//! order, so identical tensors always produce the identical file digest.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::identity::canonical;

/// Largest accepted header (the reference implementation uses 100 MB).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;
const METADATA_KEY: &str = "__metadata__";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    U8,
    U16,
    U32,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl Dtype {
    pub const fn size(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SafetensorsError {
    #[error("safetensors: {0}")]
    Invalid(String),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, SafetensorsError> {
    Err(SafetensorsError::Invalid(msg.into()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

/// A tensor to serialize: raw little-endian bytes plus dtype and shape.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a> {
    pub dtype: Dtype,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

fn element_count(shape: &[u64]) -> Result<u64, SafetensorsError> {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| SafetensorsError::Invalid("shape element count overflows".into()))
}

/// f32 slice as little-endian bytes.
pub fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Serializes `tensors` (keyed by name) and string metadata.
pub fn serialize(
    tensors: &BTreeMap<String, TensorRef<'_>>,
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, SafetensorsError> {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for (name, t) in tensors {
        if name == METADATA_KEY || name.is_empty() {
            return invalid(format!("invalid tensor name {name:?}"));
        }
        let len = element_count(t.shape)?
            .checked_mul(t.dtype.size())
            .ok_or_else(|| SafetensorsError::Invalid("tensor size overflows".into()))?;
        if len != t.data.len() as u64 {
            return invalid(format!("tensor {name}: shape needs {len} bytes, got {}", t.data.len()));
        }
        let info = TensorInfo { dtype: t.dtype, shape: t.shape.to_vec(), data_offsets: [offset, offset + len] };
        header.insert(name.clone(), serde_json::to_value(info).map_err(|e| SafetensorsError::Invalid(e.to_string()))?);
        offset += len;
    }
    if !metadata.is_empty() {
        header.insert(METADATA_KEY.into(), serde_json::to_value(metadata).map_err(|e| SafetensorsError::Invalid(e.to_string()))?);
    }
    let mut json = canonical::to_canonical_vec(&header).map_err(|e| SafetensorsError::Invalid(e.to_string()))?;
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + json.len() + offset as usize);
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&json);
    for t in tensors.values() {
        out.extend_from_slice(t.data);
    }
    Ok(out)
}

/// A parsed, fully validated safetensors file borrowing its bytes.
#[derive(Debug)]
pub struct Safetensors<'a> {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: BTreeMap<String, String>,
    data: &'a [u8],
}

impl<'a> Safetensors<'a> {
    /// Validates the header, dtypes, shapes and that tensor byte ranges cover
    /// the data section exactly, without gaps or overlaps.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, SafetensorsError> {
        let Some(len_bytes) = bytes.get(..8) else { return invalid("shorter than the header length field") };
        let header_len = u64::from_le_bytes(len_bytes.try_into().unwrap_or_default());
        if header_len > MAX_HEADER_BYTES || 8 + header_len > bytes.len() as u64 {
            return invalid(format!("header length {header_len} out of range"));
        }
        let header_bytes = &bytes[8..8 + header_len as usize];
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(header_bytes).map_err(|e| SafetensorsError::Invalid(format!("header JSON: {e}")))?;
        let data = &bytes[8 + header_len as usize..];
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in header {
            if name == METADATA_KEY {
                metadata = serde_json::from_value(value).map_err(|e| SafetensorsError::Invalid(format!("metadata: {e}")))?;
                continue;
            }
            let info: TensorInfo =
                serde_json::from_value(value).map_err(|e| SafetensorsError::Invalid(format!("tensor {name}: {e}")))?;
            let [begin, end] = info.data_offsets;
            let need = element_count(&info.shape)?.checked_mul(info.dtype.size());
            if begin > end || end > data.len() as u64 || need != Some(end - begin) {
                return invalid(format!("tensor {name}: bad data_offsets {:?}", info.data_offsets));
            }
            tensors.insert(name, info);
        }
        let mut ranges: Vec<[u64; 2]> = tensors.values().map(|t| t.data_offsets).collect();
        ranges.sort_unstable();
        let mut cursor = 0;
        for [b, e] in ranges {
            if b != cursor {
                return invalid("tensor data has gaps or overlaps");
            }
            cursor = e;
        }
        if cursor != data.len() as u64 {
            return invalid("trailing bytes after the last tensor");
        }
        Ok(Self { tensors, metadata, data })
    }

    pub fn bytes(&self, name: &str) -> Option<&'a [u8]> {
        let [b, e] = self.tensors.get(name)?.data_offsets;
        Some(&self.data[b as usize..e as usize])
    }

    /// Decodes an F32 tensor.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, SafetensorsError> {
        match self.tensors.get(name) {
            Some(info) if info.dtype == Dtype::F32 => {}
            Some(info) => return invalid(format!("tensor {name} is {:?}, not F32", info.dtype)),
            None => return invalid(format!("tensor {name} not found")),
        }
        let raw = self.bytes(name).unwrap_or_default();
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Digest;

    fn sample() -> Vec<u8> {
        let a = f32_le_bytes(&[1.0, -2.5, 3.25, 0.0, 7.0, 8.0]);
        let b = vec![1u8, 2, 3];
        let mut t = BTreeMap::new();
        t.insert("layer.weight".to_string(), TensorRef { dtype: Dtype::F32, shape: &[2, 3], data: &a });
        t.insert("bytes".to_string(), TensorRef { dtype: Dtype::U8, shape: &[3], data: &b });
        let mut m = BTreeMap::new();
        m.insert("format".to_string(), "noetaryn".to_string());
        serialize(&t, &m).unwrap()
    }

    #[test]
    fn round_trip_and_alignment() {
        let bytes = sample();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        assert_eq!(header_len % 8, 0);
        let st = Safetensors::parse(&bytes).unwrap();
        assert_eq!(st.f32("layer.weight").unwrap(), vec![1.0, -2.5, 3.25, 0.0, 7.0, 8.0]);
        assert_eq!(st.bytes("bytes").unwrap(), &[1, 2, 3]);
        assert_eq!(st.metadata["format"], "noetaryn");
        assert_eq!(st.tensors["layer.weight"].shape, vec![2, 3]);
        assert!(st.f32("bytes").is_err());
    }

    #[test]
    fn output_is_deterministic() {
        assert_eq!(Digest::of(&sample()), Digest::of(&sample()));
        let text = String::from_utf8_lossy(&sample()[8..120]).into_owned();
        assert!(text.starts_with(r#"{"__metadata__":{"format":"noetaryn"},"bytes":{"data_offsets":[0,3]"#), "{text}");
    }

    #[test]
    fn rejects_malformed_files() {
        let good = sample();
        assert!(Safetensors::parse(&good[..4]).is_err());
        let mut truncated = good.clone();
        truncated.pop();
        assert!(Safetensors::parse(&truncated).is_err(), "data shorter than offsets");
        let mut extra = good.clone();
        extra.push(0);
        assert!(Safetensors::parse(&extra).is_err(), "trailing bytes");
        let mut huge = good;
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Safetensors::parse(&huge).is_err());
        let a = [0u8; 4];
        let mut t = BTreeMap::new();
        t.insert("x".to_string(), TensorRef { dtype: Dtype::F32, shape: &[2], data: &a });
        assert!(serialize(&t, &BTreeMap::new()).is_err(), "shape/data mismatch");
    }
}
