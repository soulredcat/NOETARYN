// SPDX-License-Identifier: Apache-2.0
//! The whole step: gradients, the device-side gradient norm and clipping,
//! the AdamW update with its BF16 mirror, state transfers, and the
//! [`Stepper`] over the engine.

use std::io;

use crate::model::Layout;
use crate::training::{Stepper, TrainConfig, TrainState};

use super::*;

impl MixedEngine {
    /// Forward and backward over `windows` (`batch` windows of `ctx + 1`
    /// tokens). Leaves the gradient of `loss_scale · Σ NLL` in the device
    /// gradient buffer; returns the summed NLL in nats.
    pub fn gradients(&mut self, windows: &[u32], loss_scale: f32) -> Result<f64, GpuError> {
        self.upload_batch(windows)?;
        self.zero(self.w.g.ptr, 4 * self.layout.total)?;
        for i in 0..self.batch / self.micro {
            self.forward(i)?;
            self.head(i, loss_scale)?;
            self.backward(i)?;
        }
        let mut losses = vec![0f32; self.batch * self.layout.config.ctx];
        self.download(self.a.losses.ptr, &mut losses)?;
        Ok(losses.iter().map(|&x| f64::from(x)).sum())
    }

    /// Global gradient norm (FP64, fixed order), clipping and one AdamW
    /// update at `lr` with bias correction for `step` (0-based), all on the
    /// device; refreshes the BF16 mirror. Returns the pre-clip norm.
    pub fn update(&mut self, cfg: &TrainConfig, step: u64, lr: f32) -> Result<f64, GpuError> {
        let total = self.layout.total;
        let tt = (step + 1) as i32;
        self.host.scalars = [lr, 1.0 - cfg.beta1.powi(tt), 1.0 - cfg.beta2.powi(tt)];
        self.upload_f32(&self.a.scalars, &self.host.scalars)?;
        let (a, w) = (&self.a, &self.w);
        let chunks = total.div_ceil(NORM_CHUNK);
        self.launch("sumsq_partial", per_row(chunks), &[A::P(a.norm_part.ptr), A::P(w.g.ptr), long(total), long(NORM_CHUNK)])?;
        self.launch("norm_clip", per_row(1), &[A::P(a.norm.ptr), A::P(a.clip.ptr), A::P(a.norm_part.ptr), int(chunks), A::F(cfg.grad_clip)])?;
        let (split, shift) = self.mirror_shift();
        let args = [
            A::P(w.p.ptr),
            A::P(w.m.ptr),
            A::P(w.v.ptr),
            A::P(w.p16.ptr),
            A::P(w.g.ptr),
            A::P(w.mask.ptr),
            A::P(a.scalars.ptr),
            A::P(a.clip.ptr),
            long(total),
            long(split),
            long(shift),
            A::F(cfg.beta1),
            A::F(cfg.beta2),
            A::F(cfg.eps),
            A::F(cfg.weight_decay),
        ];
        self.launch("adamw", grid(total), &args)?;
        let mut norm = [0f64];
        self.download(a.norm.ptr, &mut norm)?;
        Ok(norm[0])
    }

    pub fn gradient_host(&self) -> Result<Vec<f32>, GpuError> {
        let mut out = vec![0f32; self.layout.total];
        self.download(self.w.g.ptr, &mut out)?;
        Ok(out)
    }

    /// Copies the master weights and AdamW moments into `state`.
    pub fn download_state(&self, state: &mut TrainState) -> Result<(), GpuError> {
        self.download(self.w.p.ptr, &mut state.params)?;
        self.download(self.w.m.ptr, &mut state.m)?;
        self.download(self.w.v.ptr, &mut state.v)
    }
}

/// [`Stepper`] over a [`MixedEngine`] sized for the configured batch.
#[derive(Debug)]
pub struct MixedStepper<'a> {
    cfg: &'a TrainConfig,
    engine: MixedEngine,
    ordinal: usize,
}

impl<'a> MixedStepper<'a> {
    pub fn new(cfg: &'a TrainConfig, layout: &Layout, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        Ok(Self { cfg, engine: MixedEngine::new(layout, cfg.batch_sequences, state, ordinal)?, ordinal })
    }
}

impl Stepper for MixedStepper<'_> {
    fn step(&mut self, windows: &[u32], state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        let loss_scale = 1.0 / (self.cfg.batch_sequences * self.cfg.model.ctx) as f32;
        let nll = self.engine.gradients(windows, loss_scale)?;
        let grad_norm = self.engine.update(self.cfg, state.step, lr)?;
        Ok((nll, grad_norm))
    }

    fn sync(&mut self, state: &mut TrainState) -> io::Result<()> {
        Ok(self.engine.download_state(state)?)
    }

    fn backend(&self) -> String {
        format!("cuda-mixed:{} micro-batch {}", self.ordinal, self.engine.micro_batch())
    }
}
