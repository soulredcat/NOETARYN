// SPDX-License-Identifier: Apache-2.0
//! Backbone training on the device: parameters, gradients and optimizer
//! moments stay in device memory; each update sums the gradient of a batch
//! over its micro-batches in a fixed order, then applies the Muon/AdamW
//! hybrid. Implements [`BackboneBackend`] for the training loop.

use std::io;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};

use crate::backbone::{BackboneLayout, Hybrid, Loss, Objective};
use crate::training::backbone::BackboneBackend;
use crate::training::TrainState;

use super::super::muon::HybridUpdate;
use super::super::{err, GpuError};
use super::BackboneEngine;

pub struct BackboneStepper {
    pub(super) stream: Arc<CudaStream>,
    pub(super) engine: BackboneEngine,
    pub(super) update: HybridUpdate,
    weights: Objective,
    ctx: usize,
    micro: usize,
    pub(super) params: CudaSlice<f32>,
    pub(super) grads: CudaSlice<f32>,
    pub(super) m: CudaSlice<f32>,
    pub(super) v: CudaSlice<f32>,
}

impl std::fmt::Debug for BackboneStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackboneStepper").field("engine", &self.engine).field("micro", &self.micro).finish_non_exhaustive()
    }
}

impl BackboneStepper {
    /// Loads `state` onto CUDA device `device`, with micro-batches of
    /// `micro` sequences.
    pub fn new(device: usize, layout: &BackboneLayout, optimizer: Hybrid, weights: Objective, micro: usize, state: &TrainState) -> Result<Self, GpuError> {
        let stream = CudaContext::new(device).map_err(err)?.default_stream();
        let engine = BackboneEngine::new(stream.clone(), layout, micro)?;
        let update = HybridUpdate::new(stream.clone(), layout, optimizer)?;
        let up = |host: &[f32]| stream.clone_htod(host).map_err(err);
        let (params, m, v) = (up(&state.params)?, up(&state.m)?, up(&state.v)?);
        let grads = stream.alloc_zeros::<f32>(layout.total).map_err(err)?;
        Ok(Self { engine, update, weights, ctx: layout.config.ctx, micro, params, grads, m, v, stream })
    }

    pub(super) fn ptr(&self, s: &CudaSlice<f32>) -> u64 {
        s.device_ptr(&self.stream).0
    }
}

impl BackboneBackend for BackboneStepper {
    fn step(&mut self, windows: &[Vec<u32>], step: u64, lr: f32) -> io::Result<(Loss, f64)> {
        if windows.is_empty() || !windows.len().is_multiple_of(self.micro) {
            return Err(io::Error::other(format!("a batch of {} windows does not split into micro-batches of {}", windows.len(), self.micro)));
        }
        self.stream.memset_zeros(&mut self.grads).map_err(err)?;
        let scale = 1.0 / (windows.len() * self.ctx) as f64;
        let (p, g) = (self.ptr(&self.params), self.ptr(&self.grads));
        let mut total = Loss { value: 0.0, nll: 0.0, count: 0 };
        for chunk in windows.chunks(self.micro) {
            // SAFETY: `params` and `grads` hold the layout's total length on the stream.
            let loss = unsafe { self.engine.gradient(p, g, chunk, None, scale, self.weights) }?;
            (total.value, total.nll, total.count) = (total.value + loss.value, total.nll + loss.nll, total.count + loss.count);
        }
        let (m, v) = (self.ptr(&self.m), self.ptr(&self.v));
        // SAFETY: the four buffers hold the layout's total length on the stream.
        let norm = unsafe { self.update.run(p, g, m, v, step, lr) }?;
        Ok((total, norm))
    }

    fn loss(&mut self, windows: &[Vec<u32>], targets: &[u32]) -> io::Result<Loss> {
        // SAFETY: `params` holds the layout's total length on the stream.
        Ok(unsafe { self.engine.loss(self.ptr(&self.params), windows, Some(targets), 1.0, self.weights) }?)
    }

    fn sync(&mut self, state: &mut TrainState) -> io::Result<()> {
        for (host, dev) in [(&mut state.params, &self.params), (&mut state.m, &self.m), (&mut state.v, &self.v)] {
            *host = self.stream.clone_dtoh(dev).map_err(err)?;
        }
        Ok(())
    }
}
