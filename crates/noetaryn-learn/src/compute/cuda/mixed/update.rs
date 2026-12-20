// SPDX-License-Identifier: Apache-2.0
//! The whole step: gradients, the device-side gradient norm and clipping,
//! the AdamW update with its BF16 mirror, state transfers, and the
//! [`Stepper`] that replays the step as one captured graph.

use std::fmt;
use std::io;

use cudarc::driver::{sys, CudaGraph};

use crate::evaluation::scoring::{language_tokens, LanguageMetrics, TokenDocs};
use crate::evaluation::windows::dialogue_tokens;
use crate::model::Layout;
use crate::training::{StepBatch, Stepper, TrainConfig, TrainState};

use super::*;

impl MixedEngine {
    /// Forward and backward over `windows` (`batch` windows of `ctx + 1`
    /// tokens). Leaves the gradient of `loss_scale · Σ NLL` in the device
    /// gradient buffer; returns the summed NLL in nats.
    pub fn gradients(&mut self, windows: &[u32], loss_scale: f32) -> Result<f64, GpuError> {
        self.gradients_targets(windows, None, loss_scale)
    }

    /// Whole-batch gradient with an explicit target mask, for oracle checks.
    pub fn gradients_targets(&mut self, windows: &[u32], targets: Option<&[u32]>, loss_scale: f32) -> Result<f64, GpuError> {
        self.gradients_batch(StepBatch { windows, targets, slots: None }, loss_scale)
    }

    pub fn gradients_batch(&mut self, batch: StepBatch<'_>, loss_scale: f32) -> Result<f64, GpuError> {
        self.stage(batch)?;
        self.host.scalars.slice_mut()[3] = loss_scale;
        self.enqueue_inputs()?;
        self.enqueue_gradients()?;
        self.enqueue_outputs()?;
        self.stream.synchronize().map_err(err)?;
        Ok(self.staged_nll())
    }

    /// Summed NLL of the last finished step, in nats, in position order.
    fn staged_nll(&self) -> f64 {
        self.host.losses.slice().iter().map(|&x| f64::from(x)).sum()
    }

    /// Writes the learning rate and the AdamW bias corrections of `step`
    /// (0-based) into the host batch.
    fn stage_scalars(&mut self, cfg: &TrainConfig, step: u64, lr: f32, loss_scale: f32) {
        let tt = (step + 1) as i32;
        self.host.scalars.slice_mut().copy_from_slice(&[lr, 1.0 - cfg.beta1.powi(tt), 1.0 - cfg.beta2.powi(tt), loss_scale]);
    }

    /// Queues forward and backward over the staged batch, micro-batch by
    /// micro-batch, into the zeroed gradient buffer.
    fn enqueue_gradients(&self) -> Result<(), GpuError> {
        self.zero(self.w.g.ptr, 4 * self.layout.total)?;
        for i in 0..self.batch / self.micro {
            self.forward(i)?;
            self.head(i)?;
            self.backward(i)?;
        }
        Ok(())
    }

    /// Queues the global gradient norm (FP64, fixed order), clipping and one
    /// AdamW update from the device-side scalars; refreshes the BF16 mirror.
    fn enqueue_update(&self, cfg: &TrainConfig) -> Result<(), GpuError> {
        let total = self.layout.total;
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
        self.launch("adamw", grid(total), &args)
    }

    /// Queues one whole training step over the staged batch and scalars:
    /// input copies, gradients, update and output copies.
    fn enqueue_step(&mut self, cfg: &TrainConfig) -> Result<(), GpuError> {
        self.enqueue_inputs()?;
        self.enqueue_gradients()?;
        self.enqueue_update(cfg)?;
        self.enqueue_outputs()
    }

    /// Records one whole training step into a graph without running it.
    fn capture_step(&mut self, cfg: &TrainConfig) -> Result<CudaGraph, GpuError> {
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).map_err(err)?;
        let queued = self.enqueue_step(cfg);
        let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        queued?;
        let graph = graph.map_err(err)?.ok_or_else(|| GpuError("the captured step holds no work".into()))?;
        graph.upload().map_err(err)?;
        Ok(graph)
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

/// [`Stepper`] over a [`MixedEngine`] sized for the configured batch. The
/// first step runs directly, which also prepares every product plan and
/// kernel; it is then recorded as one graph that every later step replays
/// with a single launch. While the second step records, other threads of
/// the process must not load modules, allocate or synchronize on the same
/// device: CUDA would invalidate the recording, and the step would fail.
pub struct MixedStepper<'a> {
    cfg: &'a TrainConfig,
    /// Declared before the engine: dropped before the memory it addresses.
    graph: Option<CudaGraph>,
    /// Validation in FP32 over the master weights; dropped before the engine.
    scorer: Option<InferEngine>,
    engine: MixedEngine,
    ordinal: usize,
}

impl fmt::Debug for MixedStepper<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MixedStepper").field("engine", &self.engine).field("graph", &self.graph.is_some()).finish_non_exhaustive()
    }
}

impl<'a> MixedStepper<'a> {
    pub fn new(cfg: &'a TrainConfig, layout: &Layout, state: &TrainState, ordinal: usize) -> Result<Self, GpuError> {
        let engine = MixedEngine::build_with_slots(layout, (cfg.batch_sequences, cfg.micro_batch), state, ordinal, cfg.dialogue_packing.is_some())?;
        Ok(Self { cfg, graph: None, scorer: None, engine, ordinal })
    }

    pub fn engine(&self) -> &MixedEngine {
        &self.engine
    }

    /// Reserve the shared FP32 validation workspace before any training step.
    pub fn prepare_validation(&mut self) -> Result<(), GpuError> {
        if self.scorer.is_none() {
            self.scorer = Some(self.engine.scorer(self.cfg.validation_sequences)?);
        }
        Ok(())
    }
}

impl Stepper for MixedStepper<'_> {
    fn step_batch(&mut self, batch: StepBatch<'_>, state: &mut TrainState, lr: f32) -> io::Result<(f64, f64)> {
        let (cfg, e) = (self.cfg, &mut self.engine);
        let scored = e.stage(batch)?;
        let loss_scale = 1.0 / scored as f32;
        e.stage_scalars(cfg, state.step, lr, loss_scale);
        match &self.graph {
            Some(graph) => graph.launch().map_err(err)?,
            None => e.enqueue_step(cfg)?,
        }
        e.stream.synchronize().map_err(err)?;
        if self.graph.is_none() {
            self.graph = Some(e.capture_step(cfg)?);
        }
        Ok((e.staged_nll(), e.host.norm.slice()[0]))
    }

    fn sync(&mut self, state: &mut TrainState) -> io::Result<()> {
        Ok(self.engine.download_state(state)?)
    }

    fn backend(&self) -> String {
        let packing = if self.cfg.dialogue_packing.is_some() { " packed-dialogue" } else { "" };
        format!("cuda-mixed:{} micro-batch {}{packing}", self.ordinal, self.engine.micro_batch())
    }

    /// Scores on the device, in FP32, from the master weights in place.
    fn language(&mut self, layout: &Layout, _: &TrainState, docs: &TokenDocs, threads: usize, assistant_only: bool) -> io::Result<LanguageMetrics> {
        self.prepare_validation()?;
        let scorer = self.scorer.as_mut().expect("validation workspace is prepared");
        if assistant_only {
            dialogue_tokens(scorer, layout.config.ctx, docs, threads)
        } else {
            language_tokens(scorer, docs, threads)
        }
    }
}
