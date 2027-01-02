// SPDX-License-Identifier: Apache-2.0
//! Local acquisition records and content budgets. A plan cannot grant rights.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Read};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use noetaryn_store::{Digest, Manifest, ManifestKind, ObjectRef};
use serde::{Deserialize, Serialize};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    format_version: u32,
    pub(crate) max_records: usize,
    pub(crate) max_decoded_bytes: u64,
    pub(crate) sources: Vec<Source>,
    /// An admitted, unsplit pool of the same admission policy, reference
    /// and deduplication that this run extends: its documents are carried
    /// into the new pool, and every new unit is deduplicated against them.
    #[serde(default)]
    pub(crate) extends: Option<Digest>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Source {
    pub kind: Kind,
    license: String,
    attribution: String,
    pub file: Blob,
    pub index: Option<Blob>,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    Wikipedia,
    Oasst1,
    Oasst2,
    Dolly,
    /// Conversations NOETARYN's own generators wrote from private seeds,
    /// one `{"id", "turns"}` object per line.
    Generated,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Blob {
    pub path: PathBuf,
    pub source_id: String,
    pub sha256: Digest,
    pub bytes: u64,
    acquired_unix: u64,
}

impl Blob {
    pub fn time(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(self.acquired_unix)
    }
}

impl Source {
    pub fn blobs(&self) -> impl Iterator<Item = (&'static str, &Blob)> {
        std::iter::once(("raw", &self.file)).chain(self.index.iter().map(|i| ("index", i)))
    }

    pub fn raw(&self) -> Result<Manifest> {
        let mut fields = BTreeMap::from([
            ("format".into(), "noetaryn.b1.raw/1".into()),
            ("kind".into(), serde_json::to_value(self.kind)?.as_str().unwrap().into()),
            ("license".into(), self.license.clone()),
            ("attribution".into(), self.attribution.clone()),
        ]);
        let mut refs = vec![];
        for (role, b) in self.blobs() {
            fields.insert(format!("{role}.source"), b.source_id.clone());
            fields.insert(format!("{role}.acquired_unix"), b.acquired_unix.to_string());
            refs.push(ObjectRef {
                role: role.into(),
                sha256: b.sha256,
                bytes: b.bytes,
            });
        }
        Ok(Manifest::new(ManifestKind::Dataset, vec![], refs, fields)?)
    }
}

impl Plan {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.format_version != 1
            || self.max_records == 0
            || self.max_decoded_bytes == 0
            || self.sources.is_empty()
            || self.sources.len() > 64
        {
            return Err("expected B1 plan v1, positive budgets and 1..64 sources".into());
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let mut ids = HashSet::new();
        for source in &self.sources {
            let license = match source.kind {
                Kind::Wikipedia => "CC-BY-SA-4.0 AND GFDL",
                Kind::Dolly => "CC-BY-SA-3.0",
                Kind::Oasst1 | Kind::Oasst2 | Kind::Generated => "Apache-2.0",
            };
            if source.license != license
                || source.attribution.trim().is_empty()
                || (source.kind == Kind::Wikipedia) != source.index.is_some()
            {
                return Err(
                    "source license, attribution or multistream index does not match the source kind".into(),
                );
            }
            for (_, b) in source.blobs() {
                if b.bytes == 0
                    || b.acquired_unix == 0
                    || b.acquired_unix > now
                    || b.source_id.trim().is_empty()
                    || b.source_id.contains(char::is_control)
                    || !ids.insert(&b.source_id)
                {
                    return Err("invalid or repeated source identifier, byte count or acquisition time".into());
                }
            }
            source.raw()?.encode()?;
        }
        Ok(())
    }
}

/// Read exactly one bounded UTF-8 line. Reject oversized unterminated lines
/// before allocating memory for the rest of the input.
pub(crate) fn line(input: &mut impl BufRead, limit: usize, remaining: &mut u64) -> Result<Option<String>> {
    let mut s = String::new();
    let len = input.take((limit as u64).min(*remaining) + 1).read_line(&mut s)?;
    if len > limit || len as u64 > *remaining {
        return Err("line or decompression budget exceeded".into());
    }
    *remaining -= len as u64;
    Ok((len != 0).then_some(s))
}
