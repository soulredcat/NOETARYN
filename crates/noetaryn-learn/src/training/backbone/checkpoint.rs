// SPDX-License-Identifier: Apache-2.0
//! Resumable checkpoints of backbone training, in Safetensors: each tensor's
//! parameters under `param/`, its Muon momentum or AdamW first moment under
//! `m/`, and the second moment of AdamW tensors under `v/` (Muon keeps
//! none); the step, the sampler state, the run configuration and, for a
//! mixed run, its mixture state in the metadata. Alignment padding is not
//! stored and loads as zero.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use noetaryn_store::formats::safetensors::{self, Dtype, Safetensors, TensorRef};
use noetaryn_store::Digest;

use crate::backbone::{BackboneLayout, Rule};
use crate::training::checkpoint::{bad, rng_from_hex, rng_hex};
use crate::training::mixture::MixtureState;
use crate::training::{write_atomic, TrainState};

use super::BackboneTrainConfig;

pub const BACKBONE_CHECKPOINT_FORMAT: &str = "noetaryn.backbone-checkpoint";
const VERSION: &str = "1";

/// The stored moments of a tensor under `rule`.
fn moments(rule: Rule) -> &'static [&'static str] {
    match rule {
        Rule::Muon { .. } => &["param", "m"],
        Rule::AdamW { .. } => &["param", "m", "v"],
    }
}

fn buffer<'a>(state: &'a TrainState, prefix: &str) -> &'a [f32] {
    match prefix {
        "param" => &state.params,
        "m" => &state.m,
        _ => &state.v,
    }
}

/// Atomically writes the checkpoint of `state` to `path`; returns its digest.
pub fn save_backbone_checkpoint(path: &Path, cfg: &BackboneTrainConfig, layout: &BackboneLayout, state: &TrainState) -> io::Result<String> {
    save_mixed_checkpoint(path, cfg, layout, state, None)
}

/// [`save_backbone_checkpoint`] of a run that keeps the state of its
/// branch mixture beside the sampler's.
pub fn save_mixed_checkpoint(path: &Path, cfg: &BackboneTrainConfig, layout: &BackboneLayout, state: &TrainState, mixture: Option<&MixtureState>) -> io::Result<String> {
    if cfg.mixture.is_some() != mixture.is_some() {
        return Err(bad("a mixed run's checkpoint keeps its mixture state, and only a mixed run's"));
    }
    let mut data: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    for (t, rule) in layout.tensors.iter().zip(layout.rules()) {
        let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        for prefix in moments(rule) {
            let values = &buffer(state, prefix)[t.offset..t.offset + t.len()];
            data.push((format!("{prefix}/{}", t.name), shape.clone(), safetensors::f32_le_bytes(values)));
        }
    }
    let tensors: BTreeMap<String, TensorRef<'_>> = data.iter().map(|(name, shape, bytes)| (name.clone(), TensorRef { dtype: Dtype::F32, shape, data: bytes })).collect();
    let mut metadata = BTreeMap::from([
        ("format".to_owned(), BACKBONE_CHECKPOINT_FORMAT.to_owned()),
        ("format_version".to_owned(), VERSION.to_owned()),
        ("step".to_owned(), state.step.to_string()),
        ("sampler_state".to_owned(), rng_hex(&state.sampler)),
        ("train_config".to_owned(), serde_json::to_string(cfg).map_err(io::Error::other)?),
    ]);
    if let Some(m) = mixture {
        metadata.insert("mixture_state".to_owned(), serde_json::to_string(m).map_err(io::Error::other)?);
    }
    let bytes = safetensors::serialize(&tensors, &metadata).map_err(io::Error::other)?;
    write_atomic(path, &bytes)?;
    Ok(Digest::of(&bytes).to_hex())
}

#[derive(Debug, Clone)]
pub struct LoadedBackbone {
    pub config: BackboneTrainConfig,
    pub layout: BackboneLayout,
    pub state: TrainState,
    /// The branch mixture of a mixed run.
    pub mixture: Option<MixtureState>,
}

/// Reads and validates a checkpoint: its format, configuration, and exactly
/// the tensors of the layout with their shapes and finite values.
pub fn load_backbone_checkpoint(bytes: &[u8]) -> io::Result<LoadedBackbone> {
    let st = Safetensors::parse(bytes).map_err(|e| bad(e.to_string()))?;
    let meta = |key: &str| st.metadata.get(key).map(String::as_str).ok_or_else(|| bad(format!("checkpoint metadata lacks {key}")));
    if meta("format")? != BACKBONE_CHECKPOINT_FORMAT || meta("format_version")? != VERSION {
        return Err(bad(format!("not a {BACKBONE_CHECKPOINT_FORMAT} of version {VERSION}")));
    }
    let config: BackboneTrainConfig = serde_json::from_str(meta("train_config")?).map_err(|e| bad(e.to_string()))?;
    config.validate().map_err(bad)?;
    let step = meta("step")?.parse().map_err(|_| bad("invalid step"))?;
    let sampler = rng_from_hex(meta("sampler_state")?).ok_or_else(|| bad("invalid sampler state"))?;
    let mixture: Option<MixtureState> = st.metadata.get("mixture_state").map(|m| serde_json::from_str(m)).transpose().map_err(|e| bad(e.to_string()))?;
    if config.mixture.is_some() != mixture.is_some() {
        return Err(bad("a mixed run's checkpoint keeps its mixture state, and only a mixed run's"));
    }
    let layout = BackboneLayout::new(config.backbone.clone());
    let (mut params, mut m, mut v) = (vec![0.0; layout.total], vec![0.0; layout.total], vec![0.0; layout.total]);
    let mut stored = 0;
    for (t, rule) in layout.tensors.iter().zip(layout.rules()) {
        let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        for prefix in moments(rule) {
            let name = format!("{prefix}/{}", t.name);
            let info = st.tensors.get(&name).ok_or_else(|| bad(format!("checkpoint lacks {name}")))?;
            let values = st.f32(&name).map_err(|e| bad(e.to_string()))?;
            if info.shape != shape || values.len() != t.len() || values.iter().any(|x| !x.is_finite()) {
                return Err(bad(format!("{name} has the wrong shape or a nonfinite value")));
            }
            let out = match *prefix { "param" => &mut params, "m" => &mut m, _ => &mut v };
            out[t.offset..t.offset + t.len()].copy_from_slice(&values);
            stored += 1;
        }
    }
    if st.tensors.len() != stored {
        return Err(bad("checkpoint holds tensors outside the layout"));
    }
    Ok(LoadedBackbone { config, layout, state: TrainState { step, params, m, v, sampler }, mixture })
}
