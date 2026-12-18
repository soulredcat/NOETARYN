// SPDX-License-Identifier: Apache-2.0
//! Model shape ([`ModelConfig`]) and the flat parameter layout ([`Layout`]) shared by every backend.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

use super::Steps;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub d_ff: usize,
    #[serde(default, skip_serializing_if = "Steps::is_shared")]
    pub steps: Steps,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<(), String> {
        let c = self;
        if [c.vocab, c.ctx, c.d_model, c.n_layer, c.n_head, c.d_ff].contains(&0) {
            return Err("model dimensions must be positive".into());
        }
        if !c.d_model.is_multiple_of(c.n_head) {
            return Err(format!("d_model {} is not divisible by n_head {}", c.d_model, c.n_head));
        }
        if c.parameter_count().is_none() {
            return Err("model dimensions overflow the parameter count".into());
        }
        Ok(())
    }

    /// Total parameters, with checked arithmetic before allocating a layout
    /// for a checkpoint or a declared model shape.
    pub fn parameter_count(&self) -> Option<usize> {
        let d = self.d_model;
        let ff = self.d_ff;
        let embeddings = self.vocab.checked_add(self.ctx)?.checked_mul(d)?;
        let attention = d.checked_mul(d)?.checked_mul(4)?;
        let mlp = d.checked_mul(ff)?.checked_mul(2)?;
        let biases = d.checked_mul(9)?.checked_add(ff)?;
        let block = attention.checked_add(mlp)?.checked_add(biases)?;
        embeddings.checked_add(block.checked_mul(self.n_layer)?)?.checked_add(d.checked_mul(2)?)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_head
    }

    /// Approximate training FLOPs per token (forward + backward ≈ 3× forward).
    pub fn train_flops_per_token(&self, layout: &Layout) -> f64 {
        let attn = 2.0 * self.n_layer as f64 * self.ctx as f64 * self.d_model as f64;
        6.0 * (layout.total as f64 - (self.ctx * self.d_model) as f64) + 3.0 * attn
    }
}

/// Offsets of one block's tensors in the flat parameter vector. Every
/// LayerNorm bias directly follows its gain.
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    pub ln1_g: usize,
    pub ln1_b: usize,
    pub w_qkv: usize,
    pub b_qkv: usize,
    pub w_o: usize,
    pub b_o: usize,
    pub ln2_g: usize,
    pub ln2_b: usize,
    pub w_fc: usize,
    pub b_fc: usize,
    pub w_proj: usize,
    pub b_proj: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    /// Receives weight decay (matrices and embeddings, not gains or biases).
    pub decay: bool,
}

impl TensorSpec {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub config: ModelConfig,
    pub tensors: Vec<TensorSpec>,
    pub total: usize,
    pub(super) tok: usize,
    pub(super) pos: usize,
    pub(super) layers: Vec<LayerOffsets>,
    pub(super) lnf_g: usize,
    pub(super) lnf_b: usize,
}

impl Layout {
    pub fn new(config: ModelConfig) -> Self {
        let c = config;
        let (d, ff) = (c.d_model, c.d_ff);
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, decay: bool| -> usize {
            let offset = tensors.last().map_or(0, |t| t.offset + t.len());
            tensors.push(TensorSpec { name, shape, offset, decay });
            offset
        };
        let tok = add("tok_emb".into(), vec![c.vocab, d], true);
        let pos = add("pos_emb".into(), vec![c.ctx, d], true);
        let layers = (0..c.n_layer)
            .map(|l| LayerOffsets {
                ln1_g: add(format!("h.{l}.ln1.g"), vec![d], false),
                ln1_b: add(format!("h.{l}.ln1.b"), vec![d], false),
                w_qkv: add(format!("h.{l}.attn.w_qkv"), vec![d, 3 * d], true),
                b_qkv: add(format!("h.{l}.attn.b_qkv"), vec![3 * d], false),
                w_o: add(format!("h.{l}.attn.w_o"), vec![d, d], true),
                b_o: add(format!("h.{l}.attn.b_o"), vec![d], false),
                ln2_g: add(format!("h.{l}.ln2.g"), vec![d], false),
                ln2_b: add(format!("h.{l}.ln2.b"), vec![d], false),
                w_fc: add(format!("h.{l}.mlp.w_fc"), vec![d, ff], true),
                b_fc: add(format!("h.{l}.mlp.b_fc"), vec![ff], false),
                w_proj: add(format!("h.{l}.mlp.w_proj"), vec![ff, d], true),
                b_proj: add(format!("h.{l}.mlp.b_proj"), vec![d], false),
            })
            .collect();
        let lnf_g = add("lnf.g".into(), vec![d], false);
        let lnf_b = add("lnf.b".into(), vec![d], false);
        let total = tensors.last().map_or(0, |t| t.offset + t.len());
        debug_assert_eq!(config.parameter_count(), Some(total));
        Self { config, tensors, total, tok, pos, layers, lnf_g, lnf_b }
    }

    /// Offset of the token embedding (also the tied output projection).
    pub fn tok(&self) -> usize {
        self.tok
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn layers(&self) -> &[LayerOffsets] {
        &self.layers
    }

    /// Offset of the final LayerNorm gain (its bias follows).
    pub fn lnf_g(&self) -> usize {
        self.lnf_g
    }

    /// Per-parameter weight-decay factor, one byte each: 1 for matrices and
    /// embeddings, 0 otherwise.
    pub fn decay_mask(&self) -> Vec<u8> {
        let mut mask = vec![0u8; self.total];
        for t in self.tensors.iter().filter(|t| t.decay) {
            mask[t.offset..t.offset + t.len()].fill(1);
        }
        mask
    }

    /// Random initialization: N(0, 0.02) for matrices and embeddings,
    /// residual output projections scaled by 1/sqrt(2·layers), gains 1,
    /// biases 0.
    pub fn init(&self, seed: u64) -> Vec<f32> {
        let mut p = vec![0f32; self.total];
        let mut rng = Rng::stream(seed, "init");
        let residual = 0.02 / (2.0 * self.config.n_layer as f64).sqrt();
        for t in &self.tensors {
            let slice = &mut p[t.offset..t.offset + t.len()];
            if t.name.ends_with(".g") {
                slice.fill(1.0);
            } else if t.shape.len() == 2 {
                let std = if t.name.ends_with("w_o") || t.name.ends_with("w_proj") { residual } else { 0.02 };
                for v in slice.iter_mut() {
                    *v = (rng.normal() * std) as f32;
                }
            }
        }
        p
    }
}
