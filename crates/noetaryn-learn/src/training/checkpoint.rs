// SPDX-License-Identifier: Apache-2.0
//! Resumable Safetensors checkpoints: parameters, AdamW moments, step and
//! sampler state. Format version 2 marks a model with isolated trace steps
//! (model/steps.rs), which readers of version 1 refuse rather than misread;
//! version 3 pins a token-manifest input and validation split, including the
//! base checkpoint for assistant-answer tuning. Version 4 pins the packed
//! dialogue sampler so older readers cannot resume it as single windows.
//! All earlier shared-step models remain version 1.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use noetaryn_store::formats::safetensors::{self, Dtype, Safetensors, TensorRef};
use noetaryn_store::platform::sys::available_bytes;

use crate::model::{Layout, TensorSpec};
use crate::support::rng::Rng;

use super::*;

pub const CHECKPOINT_FORMAT: &str = "noetaryn.g1-checkpoint";

pub(super) fn rng_hex(rng: &Rng) -> String {
    rng.state().iter().map(|w| format!("{w:016x}")).collect()
}

pub(super) fn rng_from_hex(s: &str) -> Option<Rng> {
    if s.len() != 64 {
        return None;
    }
    let mut words = [0u64; 4];
    for (i, w) in words.iter_mut().enumerate() {
        *w = u64::from_str_radix(&s[i * 16..(i + 1) * 16], 16).ok()?;
    }
    Some(Rng::from_state(words))
}

/// Serializes the full training state. Parameters are stored under
/// `param/<tensor>`, optimizer moments under `adam_m/` and `adam_v/`.
pub fn checkpoint_bytes(cfg: &TrainConfig, layout: &Layout, state: &TrainState) -> io::Result<Vec<u8>> {
    let mut data: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    for t in &layout.tensors {
        let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        for (prefix, buf) in [("param", &state.params), ("adam_m", &state.m), ("adam_v", &state.v)] {
            data.push((
                format!("{prefix}/{}", t.name),
                shape.clone(),
                safetensors::f32_le_bytes(&buf[t.offset..t.offset + t.len()]),
            ));
        }
    }
    let tensors: BTreeMap<String, TensorRef<'_>> = data
        .iter()
        .map(|(name, shape, bytes)| (name.clone(), TensorRef { dtype: Dtype::F32, shape, data: bytes }))
        .collect();
    let metadata = BTreeMap::from([
        ("format".to_owned(), CHECKPOINT_FORMAT.to_owned()),
        ("format_version".to_owned(), format_version(cfg).to_owned()),
        ("step".to_owned(), state.step.to_string()),
        ("sampler_state".to_owned(), rng_hex(&state.sampler)),
        ("train_config".to_owned(), serde_json::to_string(cfg).map_err(io::Error::other)?),
    ]);
    safetensors::serialize(&tensors, &metadata).map_err(io::Error::other)
}

/// Atomically replaces `path` (write, fsync, rename, directory fsync).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = dir.join(format!(".{}.tmp", path.file_name().and_then(|n| n.to_str()).unwrap_or("out")));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    fs::File::open(dir)?.sync_all()
}

/// Fails before training when the checkpoint directory cannot hold the run's
/// checkpoints. A new checkpoint is written beside the previous one, which is
/// removed only by the rename, so a run without a checkpoint needs room for
/// two.
pub fn ensure_checkpoint_room(path: &Path, parameters: usize) -> io::Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let copies = if path.exists() { 1 } else { 2 };
    let needed = checkpoint_room(parameters, copies);
    let available = available_bytes(dir)?;
    if available < needed {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            format!("{} has {available} bytes free; the run's checkpoints need {needed}", dir.display()),
        ));
    }
    Ok(())
}

/// Weights and two optimizer moments per parameter as FP32, with room for the
/// header and the run's records.
fn checkpoint_room(parameters: usize, copies: u64) -> u64 {
    const RECORDS: u64 = 64 << 20;
    (parameters as u64).saturating_mul(12).saturating_mul(copies).saturating_add(RECORDS)
}

pub fn save_checkpoint(path: &Path, cfg: &TrainConfig, layout: &Layout, state: &TrainState) -> io::Result<String> {
    let bytes = checkpoint_bytes(cfg, layout, state)?;
    write_atomic(path, &bytes)?;
    Ok(noetaryn_store::Digest::of(&bytes).to_hex())
}

#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    pub config: TrainConfig,
    pub layout: Layout,
    pub state: TrainState,
}

fn format_version(cfg: &TrainConfig) -> &'static str {
    if cfg.replay_per_million.is_some() { "5" } else if cfg.dialogue_packing.is_some() { "4" } else if cfg.corpus.is_some() { "3" } else if cfg.model.steps.is_shared() { "1" } else { "2" }
}

pub(super) fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// A validated frozen checkpoint containing the inference parameters alone.
#[derive(Debug, Clone)]
pub struct FrozenCheckpoint {
    pub config: TrainConfig,
    pub layout: Layout,
    pub step: u64,
    pub params: Vec<f32>,
}

struct CheckpointParts {
    config: TrainConfig,
    layout: Layout,
    step: u64,
    sampler: Rng,
    params: Vec<f32>,
    moments: Option<(Vec<f32>, Vec<f32>)>,
}

/// Validates one tensor, copying to `target` only when its values are needed.
fn read_tensor(st: &Safetensors<'_>, t: &TensorSpec, prefix: &str, target: Option<&mut [f32]>) -> io::Result<()> {
    let name = format!("{prefix}/{}", t.name);
    let info = st.tensors.get(&name).ok_or_else(|| bad(format!("{name}: tensor not found")))?;
    if info.dtype != Dtype::F32 {
        return Err(bad(format!("{name}: tensor is not F32")));
    }
    if !info.shape.iter().copied().eq(t.shape.iter().map(|&d| d as u64)) {
        return Err(bad(format!("{name}: shape mismatch")));
    }
    let raw = st.bytes(&name).ok_or_else(|| bad(format!("{name}: tensor data is missing")))?;
    let mut values = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c));
    if let Some(target) = target {
        for (slot, v) in target.iter_mut().zip(values) {
            if !v.is_finite() {
                return Err(bad(format!("{name}: non-finite tensor values")));
            }
            *slot = v;
        }
    } else if values.any(|v| !v.is_finite()) {
        return Err(bad(format!("{name}: non-finite tensor values")));
    }
    Ok(())
}

fn read_checkpoint(bytes: &[u8], optimizer: bool) -> io::Result<CheckpointParts> {
    let st = Safetensors::parse(bytes).map_err(|e| bad(e.to_string()))?;
    let meta = |k: &str| st.metadata.get(k).cloned().ok_or_else(|| bad(format!("checkpoint lacks metadata {k}")));
    let version = meta("format_version")?;
    if meta("format")? != CHECKPOINT_FORMAT || !["1", "2", "3", "4", "5"].contains(&version.as_str()) {
        return Err(bad("not a noetaryn.g1-checkpoint v1, v2, v3 or v4"));
    }
    let config: TrainConfig = serde_json::from_str(&meta("train_config")?).map_err(|e| bad(e.to_string()))?;
    config.validate().map_err(bad)?;
    if version != format_version(&config) {
        return Err(bad(format!("checkpoint version {version} does not match its trace steps or dialogue objective and packing plan")));
    }
    let total = config.model.parameter_count().ok_or_else(|| bad("checkpoint parameter count overflows"))?;
    let expected_bytes = total.checked_mul(12).ok_or_else(|| bad("checkpoint byte count overflows"))? as u64;
    let tensor_count = config.model.n_layer.checked_mul(12).and_then(|n| n.checked_add(4)).and_then(|n| n.checked_mul(3));
    let stored_bytes: u64 = st.tensors.values().map(|t| t.data_offsets[1] - t.data_offsets[0]).sum();
    if tensor_count != Some(st.tensors.len()) || stored_bytes != expected_bytes {
        return Err(bad("checkpoint tensor count or size differs from its model dimensions"));
    }
    let layout = Layout::new(config.model);
    let step: u64 = meta("step")?.parse().map_err(|_| bad("invalid step"))?;
    let sampler = rng_from_hex(&meta("sampler_state")?).ok_or_else(|| bad("invalid sampler state"))?;
    let mut params = vec![0_f32; layout.total];
    let mut moments = optimizer.then(|| (vec![0_f32; layout.total], vec![0_f32; layout.total]));
    for t in &layout.tensors {
        let range = t.offset..t.offset + t.len();
        read_tensor(&st, t, "param", Some(&mut params[range.clone()]))?;
        let (m, v) = match moments.as_mut() {
            Some((m, v)) => (Some(&mut m[range.clone()]), Some(&mut v[range])),
            None => (None, None),
        };
        read_tensor(&st, t, "adam_m", m)?;
        read_tensor(&st, t, "adam_v", v)?;
    }
    if st.tensors.len() != 3 * layout.tensors.len() {
        return Err(bad("checkpoint has unexpected tensors"));
    }
    Ok(CheckpointParts { config, layout, step, sampler, params, moments })
}

/// Restores the complete optimizer and sampler state for deterministic resume.
pub fn load_checkpoint(bytes: &[u8]) -> io::Result<LoadedCheckpoint> {
    let parts = read_checkpoint(bytes, true)?;
    let (m, v) = parts.moments.expect("training checkpoints load optimizer moments");
    Ok(LoadedCheckpoint { config: parts.config, layout: parts.layout,
        state: TrainState { step: parts.step, params: parts.params, m, v, sampler: parts.sampler } })
}

/// Validates the same complete checkpoint, retaining only the frozen parameters.
/// The optimizer tensors are checked in place without allocating their values.
pub fn load_frozen_checkpoint(bytes: &[u8]) -> io::Result<FrozenCheckpoint> {
    let parts = read_checkpoint(bytes, false)?;
    Ok(FrozenCheckpoint { config: parts.config, layout: parts.layout, step: parts.step, params: parts.params })
}
