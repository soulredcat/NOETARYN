// SPDX-License-Identifier: Apache-2.0
//! `manifest`: building and showing (segmented) manifests.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

use noetaryn_store::manifest::MAX_MANIFEST_BYTES;
use noetaryn_store::{
    EncodedManifest, ObjectStore,
    SegmentedBuilder,
};
use serde_json::json;

use crate::*;

pub(crate) fn manifest_cmd(cmd: ManifestCmd) -> Res<u8> {
    match cmd {
        ManifestCmd::Build { cas, kind, parents, attrs, list, entries, jobs } => {
            let store = open_cas(&cas, true)?;
            let attributes: BTreeMap<String, String> = attrs.into_iter().collect();
            let mut builder = SegmentedBuilder::new(kind, parents, attributes)?;
            let mut segments = 0u64;
            let mut sink = |seg: EncodedManifest| -> Res<()> {
                store.put_bytes(&seg.bytes)?;
                segments += 1;
                Ok(())
            };
            let batch_len = jobs.jobs.max(1) * 32;
            let mut batch: Vec<(String, PathBuf)> = Vec::with_capacity(batch_len);
            let mut flush = |batch: &mut Vec<(String, PathBuf)>, builder: &mut SegmentedBuilder| -> Res<()> {
                for entry in ingest_batch(&store, batch, jobs.jobs)? {
                    builder.push(entry, &mut sink)?;
                }
                batch.clear();
                Ok(())
            };
            let listed = list.map(|p| -> Res<_> { Ok(BufReader::new(File::open(p)?).lines()) }).transpose()?;
            for line in listed.into_iter().flatten() {
                let line = line?;
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let (role, path) = line.split_once('\t').ok_or_else(|| format!("list line without TAB: {line:?}"))?;
                batch.push((role.to_owned(), PathBuf::from(path)));
                if batch.len() == batch_len {
                    flush(&mut batch, &mut builder)?;
                }
            }
            for e in entries {
                let (role, path) = e.split_once('=').ok_or_else(|| format!("expected role=path, got {e:?}"))?;
                batch.push((role.to_owned(), PathBuf::from(path)));
                if batch.len() == batch_len {
                    flush(&mut batch, &mut builder)?;
                }
            }
            flush(&mut batch, &mut builder)?;
            drop(flush);
            let leaves = builder.leaf_count();
            let root = builder.finish(&mut sink)?;
            store.put_bytes(&root.bytes)?;
            print(&json!({
                "manifest": root.digest,
                "kind": kind.as_str(),
                "leaves": leaves,
                "segments": segments,
                "bytes": root.bytes.len(),
            }))?;
        }
        ManifestCmd::Show { cas, digest } => {
            let store = open_cas(&cas, false)?;
            let bytes = store.read_small(&digest, MAX_MANIFEST_BYTES as u64)?;
            EncodedManifest::decode(bytes.clone())?;
            let mut out = io::stdout().lock();
            out.write_all(&bytes)?;
            writeln!(out)?;
        }
    }
    Ok(0)
}
