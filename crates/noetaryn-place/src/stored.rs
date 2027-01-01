// SPDX-License-Identifier: Apache-2.0
//! The stored form of a linear placer: a magic line, the length and bytes
//! of a canonical JSON header (its settings and the identity of its subject
//! tree), then every classifier's biases and weights as little-endian
//! 32-bit floats. The layout of the classifiers follows from the tree, so
//! decoding checks it against the tree it is given.

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::linear::{Linear, LinearConfig};
use crate::subjects::SubjectTree;
use crate::Result;

const MAGIC: &[u8] = b"noetaryn.place.linear 1\n";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    config: LinearConfig,
    subjects_sha256: Digest,
}

impl Linear {
    /// The stored form of a placer trained on `tree`.
    pub fn encode(&self, tree: &SubjectTree) -> Result<Vec<u8>> {
        let header = canonical::to_canonical_vec(&Header { config: self.config.clone(), subjects_sha256: tree.digest()? })?;
        let mut out = MAGIC.to_vec();
        out.extend(u32::try_from(header.len())?.to_le_bytes());
        out.extend(header);
        for head in &self.heads {
            head.bias.iter().chain(&head.weights).for_each(|v| out.extend(v.to_le_bytes()));
        }
        Ok(out)
    }

    /// Decodes a placer stored for `tree`; every weight must be finite.
    pub fn decode(bytes: &[u8], tree: &SubjectTree) -> Result<Self> {
        let rest = bytes.strip_prefix(MAGIC).ok_or("not a stored linear placer")?;
        let (len, rest) = rest.split_first_chunk::<4>().ok_or("truncated linear placer")?;
        let len = u32::from_le_bytes(*len) as usize;
        let (header, mut floats) = (rest.get(..len).ok_or("truncated linear placer")?, &rest[len.min(rest.len())..]);
        let header: Header = canonical::from_canonical_slice(header)?;
        if header.subjects_sha256 != tree.digest()? {
            return Err("the linear placer was trained on another subject tree".into());
        }
        let h = tree.hierarchy()?;
        let mut linear = Linear::empty(&h, header.config)?;
        for head in &mut linear.heads {
            for v in head.bias.iter_mut().chain(head.weights.iter_mut()) {
                let (b, tail) = floats.split_first_chunk::<4>().ok_or("truncated linear placer")?;
                *v = f32::from_le_bytes(*b);
                if !v.is_finite() {
                    return Err("a linear placer weight is not finite".into());
                }
                floats = tail;
            }
        }
        if !floats.is_empty() {
            return Err("trailing bytes after the linear placer".into());
        }
        Ok(linear)
    }
}
