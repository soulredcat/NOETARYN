// SPDX-License-Identifier: Apache-2.0
//! The stored form of a reference model: a format line, the length of a JSON
//! header, the header, then the unigram, context and bigram tables as
//! little-endian `u32`. The SHA-256 of these bytes is the model's identity.

use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::policy::ReferenceParams;
use crate::Result;

use super::counts::Counts;
use super::model::{Calibration, Reference};

const MAGIC: &[u8] = b"noetaryn.admission.reference 1\n";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    params: ReferenceParams,
    tokens: u64,
    function: Vec<u32>,
    calibration: Calibration,
}

fn put(out: &mut Vec<u8>, table: &[u32]) {
    out.reserve(table.len() * 4);
    table.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
}

fn take(bytes: &mut &[u8], len: usize) -> Result<Vec<u32>> {
    let (head, rest) = bytes.split_at_checked(len * 4).ok_or("reference model is truncated")?;
    *bytes = rest;
    Ok(head.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

impl Reference {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let header = serde_json::to_vec(&Header {
            params: self.params.clone(),
            tokens: self.counts.tokens,
            function: self.function.clone(),
            calibration: self.calibration.clone(),
        })?;
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        put(&mut out, &self.counts.unigram);
        put(&mut out, &self.counts.context);
        put(&mut out, &self.counts.bigram);
        Ok(out)
    }

    pub fn digest(&self) -> Result<Digest> {
        Ok(Digest::of(&self.encode()?))
    }

    /// Decodes a stored model; any trailing, missing or inconsistent byte fails.
    pub fn decode(mut bytes: &[u8]) -> Result<Self> {
        bytes = bytes.strip_prefix(MAGIC).ok_or("not a reference model")?;
        let (len, rest) = bytes.split_at_checked(8).ok_or("reference model is truncated")?;
        let len = usize::try_from(u64::from_le_bytes(len.try_into()?))?;
        let (header, mut rest) = rest.split_at_checked(len).ok_or("reference header is truncated")?;
        let header: Header = serde_json::from_slice(header)?;
        let p = &header.params;
        if !(10..=26).contains(&p.unigram_log2) || !(10..=28).contains(&p.bigram_log2) {
            return Err("reference table sizes are out of range".into());
        }
        let mut counts = Counts::new(p);
        counts.tokens = header.tokens;
        counts.unigram = take(&mut rest, 1 << p.unigram_log2)?;
        counts.context = take(&mut rest, 1 << p.unigram_log2)?;
        counts.bigram = take(&mut rest, 1 << p.bigram_log2)?;
        if !rest.is_empty() || !header.function.is_sorted() || header.function.iter().any(|&b| b >> p.unigram_log2 != 0) {
            return Err("reference model has trailing bytes or invalid function words".into());
        }
        Ok(Self { params: header.params, counts, function: header.function, calibration: header.calibration })
    }
}
