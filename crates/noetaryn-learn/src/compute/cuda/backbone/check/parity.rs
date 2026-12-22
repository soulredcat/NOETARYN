// SPDX-License-Identifier: Apache-2.0
//! Qualification of the engine against the CPU reference (AGENTS.md M8):
//! the summed objective and the full gradient of a batch of random windows,
//! compared tensor by tensor.
//!
//! The backbone's gradient is ill-conditioned: the reference's own gradient
//! moves by up to about 1e-2 of its scale when the parameters move by FP32
//! rounding, mostly through the Gated DeltaNet-2 output normalization of
//! tokens whose readout is small. A fixed tolerance therefore cannot tell
//! an exact FP32 implementation from a wrong one. The objective's error and
//! each tensor's gradient error are instead bounded by the measured
//! sensitivity of the reference: its largest change over four seeded
//! relative perturbations of the parameters by the FP32 unit roundoff,
//! times a margin for FP32 accumulation in reductions of up to about a
//! hundred terms (√100), with a floor for well-conditioned quantities.
//! Two perturbations underestimated a tensor's sensitivity by a factor of
//! three or more when both happened to move its gradient little
//! (BACKBONE.md, "Engine qualification").

use cudarc::driver::{CudaContext, DevicePtr};
use serde::Serialize;

use crate::backbone::{gradient, BackboneLayout, Objective};
use crate::model::{Steps, OPEN, QUERY, STEP_ENDS};
use crate::support::rng::Rng;

use crate::compute::cuda::backbone::BackboneEngine;
use crate::compute::cuda::{err, GpuError};

pub(in crate::compute::cuda::backbone) const ROUNDOFF: f64 = 6e-8;
pub(in crate::compute::cuda::backbone) const MARGIN: f64 = 10.0;
pub(in crate::compute::cuda::backbone) const FLOOR: f64 = 1e-4;
const LOSS_FLOOR: f64 = 1e-6;
pub(in crate::compute::cuda::backbone) const PERTURBATIONS: usize = 4;

/// Agreement of the engine with the reference.
#[derive(Debug, Clone, Serialize)]
pub struct EngineParity {
    pub sequences: usize,
    /// Relative difference of the summed objective.
    pub loss_error: f64,
    /// Relative change of the reference objective under the perturbations.
    pub loss_sensitivity: f64,
    /// Largest difference between a tensor's device and reference gradient,
    /// relative to the reference gradient's largest element.
    pub max_gradient_error: f64,
    /// Largest change of a tensor's reference gradient under FP32-scale
    /// perturbations of the parameters, on the same scale.
    pub max_sensitivity: f64,
    /// Largest ratio of an error to its bound, the objective's included
    /// (pass ≤ 1).
    pub max_ratio: f64,
    /// The tensor (or `objective`) of the largest ratio.
    pub worst: String,
    pub passed: bool,
}

/// The reference objective and gradient of `windows`, summed.
fn reference(layout: &BackboneLayout, p64: &[f64], windows: &[Vec<u32>], scale: f64, weights: Objective) -> (f64, Vec<f64>) {
    let (mut value, mut sum) = (0.0, vec![0.0; layout.total]);
    for w in windows {
        let (loss, g) = gradient(layout, p64, w, None, scale, weights);
        value += loss.value;
        for (a, b) in sum.iter_mut().zip(&g) {
            *a += b;
        }
    }
    (value, sum)
}

/// Seeded random windows. With isolated steps each holds a trace (a query,
/// its opening and a step end every third token), so the isolation paths
/// run.
pub(in crate::compute::cuda::backbone) fn windows(layout: &BackboneLayout, seqs: usize, rng: &mut Rng) -> Vec<Vec<u32>> {
    let c = &layout.config;
    (0..seqs)
        .map(|_| {
            let mut w: Vec<u32> = (0..=c.ctx).map(|_| rng.below(c.vocab as u64) as u32).collect();
            if c.steps == Steps::Isolated && c.ctx >= 8 && c.vocab > QUERY as usize {
                (w[1], w[3]) = (QUERY, OPEN);
                for i in (6..c.ctx).step_by(3) {
                    w[i] = STEP_ENDS[i % 2];
                }
            }
            w
        })
        .collect()
}

/// Largest absolute difference of `a` and `b`, relative to `scale`.
fn deviation(a: &[f64], b: impl Iterator<Item = f64>, scale: f64) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / scale
}

/// Compares the objective and gradient of `seqs` seeded random windows
/// under `params` on CUDA device `device` with the reference.
pub fn parity(layout: &BackboneLayout, params: &[f32], weights: Objective, device: usize, seqs: usize, seed: u64) -> Result<EngineParity, GpuError> {
    let c = &layout.config;
    let mut rng = Rng::stream(seed, "engine-parity");
    let windows = windows(layout, seqs, &mut rng);
    let scale = 1.0 / (seqs * c.ctx) as f64;
    let p64: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
    let (value, want) = reference(layout, &p64, &windows, scale, weights);
    let shifted: Vec<(f64, Vec<f64>)> = (0..PERTURBATIONS)
        .map(|_| {
            let moved: Vec<f64> = p64.iter().map(|v| v * (1.0 + ROUNDOFF * rng.normal())).collect();
            reference(layout, &moved, &windows, scale, weights)
        })
        .collect();
    let stream = CudaContext::new(device).map_err(err)?.default_stream();
    let engine = BackboneEngine::new(stream.clone(), layout, seqs)?;
    let device_params = stream.clone_htod(params).map_err(err)?;
    let device_grads = stream.alloc_zeros::<f32>(layout.total).map_err(err)?;
    let (p, g) = (device_params.device_ptr(&stream).0, device_grads.device_ptr(&stream).0);
    // SAFETY: both buffers hold the layout's total length on `stream`.
    let loss = unsafe { engine.gradient(p, g, &windows, None, scale, weights) }?;
    let got = stream.clone_dtoh(&device_grads).map_err(err)?;
    let relative = |v: f64| (v - value).abs() / value.abs().max(f64::MIN_POSITIVE);
    let (loss_error, loss_sensitivity) = (relative(loss.value), shifted.iter().map(|s| relative(s.0)).fold(0.0, f64::max));
    let max_ratio = loss_error / LOSS_FLOOR.max(MARGIN * loss_sensitivity);
    let mut report = EngineParity { sequences: seqs, loss_error, loss_sensitivity, max_gradient_error: 0.0, max_sensitivity: 0.0, max_ratio, worst: "objective".into(), passed: false };
    for t in &layout.tensors {
        let span = t.offset..t.offset + t.len();
        let reference = &want[span.clone()];
        let scale = reference.iter().fold(f64::MIN_POSITIVE, |s, v| s.max(v.abs()));
        let error = deviation(reference, got[span.clone()].iter().map(|&v| f64::from(v)), scale);
        let sensitivity = shifted.iter().map(|s| deviation(reference, s.1[span.clone()].iter().copied(), scale)).fold(0.0, f64::max);
        let ratio = error / FLOOR.max(MARGIN * sensitivity);
        report.max_gradient_error = report.max_gradient_error.max(error);
        report.max_sensitivity = report.max_sensitivity.max(sensitivity);
        if ratio > report.max_ratio {
            (report.max_ratio, report.worst) = (ratio, t.name.clone());
        }
    }
    report.passed = report.max_ratio <= 1.0;
    Ok(report)
}
