// SPDX-License-Identifier: Apache-2.0
//! The profile of training steps on the engine (ADR-035: profiling decides
//! optimization): the throughput of whole steps, the time of the Muon/AdamW
//! update alone, and the GPU time of every kernel and product shape in one
//! further step, from events around each launch. Measurements stay private
//! (ADR-020).

use std::io;
use std::time::Instant;

use serde::Serialize;

use crate::backbone::{BackboneLayout, Hybrid, Objective};
use crate::compute::cuda::backbone::BackboneStepper;
use crate::compute::cuda::err;
use crate::support::rng::Rng;
use crate::training::backbone::BackboneBackend;
use crate::training::TrainState;

use super::windows;

#[derive(Debug, Clone, Serialize)]
pub struct KernelTime {
    pub name: String,
    pub launches: u64,
    pub seconds: f64,
    /// Fraction of the profiled step's engine GPU time.
    pub share: f64,
    /// Registers per thread, for a kernel (not a product).
    pub registers: Option<i32>,
    /// Local memory per thread, spills included, for a kernel.
    pub local_bytes: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineProfile {
    pub sequences: usize,
    pub micro_batch: usize,
    pub steps: usize,
    pub step_seconds: f64,
    pub tokens_per_second: f64,
    pub update_seconds: f64,
    /// GPU time of the engine's launches in the profiled step. With the
    /// update, far below `step_seconds` means the host bounds the step.
    pub engine_seconds: f64,
    /// Engine buffers, without parameters, gradients and moments.
    pub engine_bytes: u64,
    /// The engine's launches in the profiled step, longest first.
    pub kernels: Vec<KernelTime>,
}

/// Profiles `steps` training steps of `sequences` random windows in
/// micro-batches of `micro` on CUDA device `device`, after one warm-up step.
#[allow(clippy::too_many_arguments)]
pub fn profile(layout: &BackboneLayout, optimizer: Hybrid, weights: Objective, device: usize, sequences: usize, micro: usize, steps: usize, seed: u64) -> io::Result<EngineProfile> {
    let steps = steps.max(1);
    let state = TrainState::initialized(layout.init(seed), seed);
    let mut s = BackboneStepper::new(device, layout, optimizer, weights, micro, &state)?;
    let windows = windows(layout, sequences, &mut Rng::stream(seed, "engine-profile"));
    let lr = 1e-4;
    s.step(&windows, 1, lr)?;
    let start = Instant::now();
    for k in 0..steps {
        s.step(&windows, 2 + k as u64, lr)?;
    }
    s.stream.synchronize().map_err(err)?;
    let step_seconds = start.elapsed().as_secs_f64() / steps as f64;
    let (p, g, m, v) = (s.ptr(&s.params), s.ptr(&s.grads), s.ptr(&s.m), s.ptr(&s.v));
    let start = Instant::now();
    for k in 0..steps {
        // SAFETY: the four buffers hold the layout's total length on the stepper's stream.
        unsafe { s.update.run(p, g, m, v, 2 + (steps + k) as u64, lr) }?;
    }
    s.stream.synchronize().map_err(err)?;
    let update_seconds = start.elapsed().as_secs_f64() / steps as f64;
    s.engine.dev.profiling();
    s.step(&windows, 2 + 2 * steps as u64, lr)?;
    let launches = s.engine.dev.profile()?;
    let total: f64 = launches.iter().map(|k| k.2).sum();
    let mut kernels = Vec::with_capacity(launches.len());
    for (name, launches, seconds) in launches {
        let resources = s.engine.dev.resources(&name)?;
        kernels.push(KernelTime { name, launches, seconds, share: seconds / total.max(f64::MIN_POSITIVE), registers: resources.map(|r| r.0), local_bytes: resources.map(|r| r.1) });
    }
    kernels.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
    let tokens = (sequences * layout.config.ctx) as f64;
    Ok(EngineProfile { sequences, micro_batch: micro, steps, step_seconds, tokens_per_second: tokens / step_seconds, update_seconds, engine_seconds: total, engine_bytes: s.engine.dev.bytes, kernels })
}
