// SPDX-License-Identifier: Apache-2.0
//! Gradient clipping and the AdamW update, host transfers of the state, and
//! the [`Stepper`] over the engine.

use std::io;

use crate::model::Layout;
use crate::training::{Stepper, TrainConfig, TrainState};

use super::*;

impl GpuEngine {
    /// Global gradient norm (fixed-order, accumulated in f64), clipping and
    /// one AdamW update at `lr` with bias correction for `step` (0-based).
    pub fn adamw(&mut self, cfg: &TrainConfig, step: u64, lr: f32) -> Result<f64, GpuError> {
        let total = self.layout.total;
        let chunks = total.div_ceil(NORM_CHUNK);
        self.launch("sumsq_partial", per_row(chunks), &[A::P(self.a.norm_part.ptr), A::P(self.g.at(0)), long(total), long(NORM_CHUNK)])?;
        let mut partial = vec![0f64; chunks];
        self.download(self.a.norm_part.ptr, &mut partial)?;
        let grad_norm = partial.iter().sum::<f64>().sqrt();
        let clip = if grad_norm > f64::from(cfg.grad_clip) { (f64::from(cfg.grad_clip) / grad_norm) as f32 } else { 1.0 };
        let tt = (step + 1) as i32;
        let (bc1, bc2) = (1.0 - cfg.beta1.powi(tt), 1.0 - cfg.beta2.powi(tt));
        let args = [
            A::P(self.p.at(0)),
            A::P(self.m.at(0)),
            A::P(self.v.at(0)),
            A::P(self.g.at(0)),
            A::P(self.mask.at(0)),
            long(total),
            A::F(lr),
            A::F(cfg.beta1),
            A::F(cfg.beta2),
            A::F(cfg.eps),
            A::F(cfg.weight_decay),
            A::F(bc1),
            A::F(bc2),
            A::F(clip),
        ];
        self.launch("adamw", grid(total), &args)?;
        Ok(grad_norm)
    }

    pub fn gradient_host(&self) -> Result<Vec<f32>, GpuError> {
        let mut out = vec![0f32; self.layout.total];
        self.download(self.g.at(0), &mut out)?;
        Ok(out)
    }

    /// Copies parameters and AdamW moments into `state`.
    pub fn download_state(&self, state: &mut TrainState) -> Result<(), GpuError> {
        self.download(self.p.at(0), &mut state.params)?;
        self.download(self.m.at(0), &mut state.m)?;
        self.download(self.v.at(0), &mut state.v)
    }
}

/// [`Stepper`] over a [`GpuEngine`] sized for the configured batch.
#[derive(Debug)]
pub struct GpuStepper<'a> {
    pub(super) cfg: &'a TrainConfig,
    pub(super) engine: GpuEngine,
    pub(super) ordinal: usize,
}

impl<'a> GpuStepper<'a> {
    pub fn new(cfg: &'a TrainConfig, layout: &Layout, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        Ok(Self { cfg, engine: GpuEngine::new(layout, cfg.batch_sequences, state, ordinal)?, ordinal })
    }

    pub fn engine(&self) -> &GpuEngine {
        &self.engine
    }
}

impl Stepper for GpuStepper<'_> {
    fn step(&mut self, windows: &[u32], state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        let loss_scale = 1.0 / (self.cfg.batch_sequences * self.cfg.model.ctx) as f32;
        let nll = self.engine.gradients(windows, loss_scale)?;
        let grad_norm = self.engine.adamw(self.cfg, state.step, lr)?;
        Ok((nll, grad_norm))
    }

    fn sync(&mut self, state: &mut TrainState) -> io::Result<()> {
        Ok(self.engine.download_state(state)?)
    }

    fn backend(&self) -> String {
        format!("cuda:{}", self.ordinal)
    }
}
