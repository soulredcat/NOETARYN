// SPDX-License-Identifier: Apache-2.0
//! Activation buffers of the CPU model for one sequence.

use super::*;

/// Activations of one sequence, kept for the backward pass. Sized for the
/// configured context; reused across sequences.
#[derive(Debug, Clone)]
pub struct Workspace {
    pub(super) x: Vec<f32>,
    pub(super) ln1: Vec<f32>,
    pub(super) ln1_mean: Vec<f32>,
    pub(super) ln1_rstd: Vec<f32>,
    pub(super) qkv: Vec<f32>,
    pub(super) att: Vec<f32>,
    pub(super) attn_y: Vec<f32>,
    pub(super) xmid: Vec<f32>,
    pub(super) ln2: Vec<f32>,
    pub(super) ln2_mean: Vec<f32>,
    pub(super) ln2_rstd: Vec<f32>,
    pub(super) fc_pre: Vec<f32>,
    pub(super) fc_act: Vec<f32>,
    pub(super) lnf: Vec<f32>,
    pub(super) lnf_mean: Vec<f32>,
    pub(super) lnf_rstd: Vec<f32>,
    pub(super) logits: Vec<f32>,
    // backward scratch
    pub(super) dx: Vec<f32>,
    pub(super) dxmid: Vec<f32>,
    pub(super) dln: Vec<f32>,
    pub(super) dy: Vec<f32>,
    pub(super) dqkv: Vec<f32>,
    pub(super) dfc: Vec<f32>,
    pub(super) dp: Vec<f32>,
    /// Position and attention hole of each token (steps.rs).
    pub(super) slots: Vec<Slot>,
}

impl Workspace {
    pub fn new(c: &ModelConfig) -> Self {
        let (t, d, l, h, ff, v) = (c.ctx, c.d_model, c.n_layer, c.n_head, c.d_ff, c.vocab);
        let z = |n: usize| vec![0f32; n];
        Self {
            x: z((l + 1) * t * d),
            ln1: z(l * t * d),
            ln1_mean: z(l * t),
            ln1_rstd: z(l * t),
            qkv: z(l * t * 3 * d),
            att: z(l * h * t * t),
            attn_y: z(l * t * d),
            xmid: z(l * t * d),
            ln2: z(l * t * d),
            ln2_mean: z(l * t),
            ln2_rstd: z(l * t),
            fc_pre: z(l * t * ff),
            fc_act: z(l * t * ff),
            lnf: z(t * d),
            lnf_mean: z(t),
            lnf_rstd: z(t),
            logits: z(t * v),
            dx: z(t * d),
            dxmid: z(t * d),
            dln: z(t * d),
            dy: z(t * d),
            dqkv: z(t * 3 * d),
            dfc: z(t * ff),
            dp: z(t),
            slots: vec![Slot::default(); t],
        }
    }
}
