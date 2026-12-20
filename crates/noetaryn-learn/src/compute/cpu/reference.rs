// SPDX-License-Identifier: Apache-2.0
//! Sequential CPU reference for verifying the training backend: the batch
//! gradient from the hand-derived backward pass ([`forward_backward`], itself
//! checked against finite differences) and the AdamW update, written plainly
//! for auditability. Used by tests and `noetaryn-learn gpu-check` only; no
//! training path runs it (ADR-022).

use std::io;

use crate::model::{forward_backward, forward_backward_window, Layout, Workspace};
use crate::training::{StepBatch, Stepper, TrainConfig, TrainState};

/// Summed NLL (nats) and gradient of `loss_scale · Σ NLL` over windows of
/// `ctx + 1` tokens, accumulated window by window in order.
pub fn batch_gradient(layout: &Layout, params: &[f32], windows: &[u32], loss_scale: f32) -> (f64, Vec<f32>) {
    batch_gradient_targets(layout, params, windows, None, loss_scale)
}

/// Whole-batch gradient for the given target mask, in the same order.
pub fn batch_gradient_targets(layout: &Layout, params: &[f32], windows: &[u32], targets: Option<&[u32]>, loss_scale: f32) -> (f64, Vec<f32>) {
    batch_gradient_input(layout, params, StepBatch { windows, targets, slots: None }, loss_scale)
}

pub fn batch_gradient_input(layout: &Layout, params: &[f32], batch: StepBatch<'_>, loss_scale: f32) -> (f64, Vec<f32>) {
    let span = layout.config.ctx + 1;
    let mut grad = vec![0f32; layout.total];
    let mut ws = Workspace::new(&layout.config);
    let ctx = layout.config.ctx;
    let nll = batch.windows.chunks(span).enumerate().map(|(i, w)| {
        let targets = batch.targets.map(|all| &all[i * ctx..(i + 1) * ctx]);
        let slots = batch.slots.map(|all| &all[i * ctx..(i + 1) * ctx]);
        match slots {
            Some(slots) => forward_backward_window(layout, params, &mut grad, &mut ws, StepBatch { windows: w, targets, slots: Some(slots) }, loss_scale).0,
            None => forward_backward(layout, params, &mut grad, &mut ws, w, targets, loss_scale).0,
        }
    }).sum();
    (nll, grad)
}

/// Global-norm clipping and one decoupled-weight-decay AdamW update with
/// bias correction for `state.step`. Returns the pre-clip gradient norm.
pub fn adamw(cfg: &TrainConfig, mask: &[u8], grad: &[f32], state: &mut TrainState, lr: f32) -> f64 {
    let grad_norm = grad.iter().map(|&g| f64::from(g) * f64::from(g)).sum::<f64>().sqrt();
    let clip = if grad_norm > f64::from(cfg.grad_clip) { (f64::from(cfg.grad_clip) / grad_norm) as f32 } else { 1.0 };
    let t = (state.step + 1) as i32;
    let (bc1, bc2) = (1.0 - cfg.beta1.powi(t), 1.0 - cfg.beta2.powi(t));
    for i in 0..grad.len() {
        let g = grad[i] * clip;
        state.m[i] = cfg.beta1 * state.m[i] + (1.0 - cfg.beta1) * g;
        state.v[i] = cfg.beta2 * state.v[i] + (1.0 - cfg.beta2) * g * g;
        let update = (state.m[i] / bc1) / ((state.v[i] / bc2).sqrt() + cfg.eps);
        state.params[i] -= lr * (update + cfg.weight_decay * f32::from(mask[i]) * state.params[i]);
    }
    grad_norm
}

/// [`Stepper`] over the reference functions, for verification runs.
#[derive(Debug)]
pub struct ReferenceStepper<'a> {
    cfg: &'a TrainConfig,
    layout: &'a Layout,
    mask: Vec<u8>,
}

impl<'a> ReferenceStepper<'a> {
    pub fn new(cfg: &'a TrainConfig, layout: &'a Layout) -> Self {
        Self { cfg, layout, mask: layout.decay_mask() }
    }
}

impl Stepper for ReferenceStepper<'_> {
    fn step_batch(&mut self, batch: StepBatch<'_>, state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        let loss_scale = 1.0 / batch.validate(self.cfg.model.ctx, self.cfg.dialogue_packing.is_some())? as f32;
        let (nll, grad) = batch_gradient_input(self.layout, &state.params, batch, loss_scale);
        Ok((nll, adamw(self.cfg, &self.mask, &grad, state, lr)))
    }

    fn sync(&mut self, _state: &mut TrainState) -> io::Result<()> {
        Ok(())
    }

    fn backend(&self) -> String {
        "reference".into()
    }
}
