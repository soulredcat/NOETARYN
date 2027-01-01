// SPDX-License-Identifier: Apache-2.0
//! Qualification of the device update against its CPU reference
//! (AGENTS.md M8): consecutive steps from the same state and gradients,
//! compared tensor by tensor. Each step starts both sides from the device's
//! state, so every comparison measures one update.

use cudarc::driver::{CudaContext, CudaSlice, DevicePtr};
use serde::Serialize;

use crate::backbone::{update, BackboneLayout, Hybrid};
use crate::support::rng::Rng;
use crate::support::worst::{exceeds, max_error, worse};
use crate::training::TrainState;

use super::super::{err, GpuError};
use super::HybridUpdate;

/// Learning rate of the compared steps.
const LR: f32 = 0.02;

/// Agreement of the device update with the reference.
#[derive(Debug, Clone, Serialize)]
pub struct OptimizerParity {
    pub steps: usize,
    /// Largest difference between a tensor's device and reference update,
    /// relative to the reference update's largest element (pass ≤ 1e-4).
    pub max_update_error: f64,
    /// Largest moment difference, relative to the moment or, when the moment
    /// is a cancellation, to the clipped gradient's scale (pass ≤ 1e-5).
    pub max_moment_error: f64,
    /// Relative difference of the pre-clip gradient norms (pass ≤ 1e-9).
    pub max_norm_error: f64,
    /// The tensor of the largest update error.
    pub worst: String,
    pub passed: bool,
}

/// Compares `steps` updates of `params` under `cfg` on CUDA device `device`
/// with the reference, from seeded standard-normal gradients.
pub fn parity(layout: &BackboneLayout, params: &[f32], cfg: Hybrid, device: usize, steps: usize, seed: u64) -> Result<OptimizerParity, GpuError> {
    let stream = CudaContext::new(device).map_err(err)?.default_stream();
    let engine = HybridUpdate::new(stream.clone(), layout, cfg)?;
    let mut state = TrainState::initialized(params.to_vec(), seed);
    let device_params = stream.clone_htod(params).map_err(err)?;
    let m = stream.alloc_zeros::<f32>(layout.total).map_err(err)?;
    let v = stream.alloc_zeros::<f32>(layout.total).map_err(err)?;
    let ptr = |s: &CudaSlice<f32>| s.device_ptr(&stream).0;
    let mut rng = Rng::stream(seed, "optimizer-parity");
    let mut report = OptimizerParity { steps, max_update_error: 0.0, max_moment_error: 0.0, max_norm_error: 0.0, worst: String::new(), passed: false };
    for step in 0..steps {
        let grad: Vec<f32> = (0..layout.total).map(|_| rng.normal() as f32).collect();
        let device_grad = stream.clone_htod(&grad).map_err(err)?;
        let before = state.params.clone();
        let want = update(&cfg, layout, &grad, &mut state, LR);
        // SAFETY: the four buffers hold `layout.total` FP32 values on `stream`.
        let got = unsafe { engine.run(ptr(&device_params), ptr(&device_grad), ptr(&m), ptr(&v), step as u64, LR) }?;
        report.max_norm_error = worse(report.max_norm_error, (got - want).abs() / want.max(f64::MIN_POSITIVE));
        let (p, mh, vh) = (stream.clone_dtoh(&device_params).map_err(err)?, stream.clone_dtoh(&m).map_err(err)?, stream.clone_dtoh(&v).map_err(err)?);
        let unit = (f64::from(cfg.grad_clip) / want).min(1.0) as f32;
        for t in &layout.tensors {
            let span = t.offset..t.offset + t.len();
            let delta = |x: &[f32]| -> Vec<f64> { x[span.clone()].iter().zip(&before[span.clone()]).map(|(a, b)| f64::from(*a) - f64::from(*b)).collect() };
            let (reference, device) = (delta(&state.params), delta(&p));
            let scale = reference.iter().fold(f64::MIN_POSITIVE, |s, x| s.max(x.abs()));
            let error = max_error(reference.iter().zip(&device).map(|(a, b)| (a - b).abs())) / scale;
            if exceeds(error, report.max_update_error) {
                (report.max_update_error, report.worst) = (error, t.name.clone());
            }
            for (host, dev, floor) in [(&state.m, &mh, unit), (&state.v, &vh, unit * unit * 1e-3)] {
                for i in span.clone() {
                    let e = f64::from((host[i] - dev[i]).abs()) / f64::from(host[i].abs().max(floor));
                    report.max_moment_error = worse(report.max_moment_error, e);
                }
            }
        }
        state.step += 1;
        state.params.copy_from_slice(&p);
        state.m.copy_from_slice(&mh);
        state.v.copy_from_slice(&vh);
    }
    report.passed = report.max_update_error <= 1e-4 && report.max_moment_error <= 1e-5 && report.max_norm_error <= 1e-9;
    Ok(report)
}
