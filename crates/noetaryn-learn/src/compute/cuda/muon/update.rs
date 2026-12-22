// SPDX-License-Identifier: Apache-2.0
//! The hybrid update on the device, tensor by tensor in layout order: the
//! global gradient norm and clip factor, then for each projection matrix
//! Muon's momentum, Frobenius normalization and Newton–Schulz iterations
//! (FP32 products through cuBLASLt, on the orientation with the smaller
//! Gram matrix), and AdamW for every other tensor.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig};

use crate::backbone::{BackboneLayout, Hybrid, Rule, NEWTON_SCHULZ};

use super::super::blas::{Elem, Gemm, Lt, Operands};
use super::super::{compile, err, grid, int, launch, long, Buf, GpuError, A, BLOCK, NORM_CHUNK};

const KERNELS: &[&str] = &["sumsq_partial", "sum_final", "clip_factor", "muon_momentum", "divide_by_norm", "transpose", "quintic_poly", "scale_add", "muon_apply", "adamw_apply"];

/// One tensor's span and rule.
#[derive(Debug, Clone, Copy)]
struct Tensor {
    offset: usize,
    len: usize,
    rule: Rule,
}

/// The update kernels, cuBLASLt and scratch space sized for the largest
/// projection matrix.
pub struct HybridUpdate {
    stream: Arc<CudaStream>,
    lt: Lt,
    kernels: HashMap<&'static str, CudaFunction>,
    cfg: Hybrid,
    total: usize,
    tensors: Vec<Tensor>,
    /// A tall matrix's Nesterov direction and update, the working
    /// orientation (`r × c`, `r ≤ c`) and the product `poly · work`.
    direction: Buf<f32>,
    work: Buf<f32>,
    mixed: Buf<f32>,
    /// Gram matrix, its square and the quintic polynomial of both.
    gram: Buf<f32>,
    square: Buf<f32>,
    poly: Buf<f32>,
    partial: Buf<f64>,
    /// Sums of squares: the gradient's (slot 0) and the current matrix's (slot 1).
    sums: Buf<f64>,
    factor: Buf<f32>,
}

impl std::fmt::Debug for HybridUpdate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridUpdate").field("cfg", &self.cfg).field("total", &self.total).finish_non_exhaustive()
    }
}

impl HybridUpdate {
    /// Compiles the kernels and allocates scratch space for `layout`.
    pub fn new(stream: Arc<CudaStream>, layout: &BackboneLayout, cfg: Hybrid) -> Result<Self, GpuError> {
        let ctx = stream.context().clone();
        let kernels = compile(&ctx, &[(include_str!("update.cu"), KERNELS)], &[])?;
        let lt = Lt::new(stream.clone())?;
        let tensors: Vec<Tensor> = layout.tensors.iter().zip(layout.rules()).map(|(t, rule)| Tensor { offset: t.offset, len: t.len(), rule }).collect();
        let (mut area, mut side) = (1, 1);
        for t in &tensors {
            if let Rule::Muon { rows, cols } = t.rule {
                area = area.max(rows * cols);
                side = side.max(rows.min(cols));
            }
        }
        let zeros64 = |len: usize| -> Result<Buf<f64>, GpuError> { Ok(Buf::new(stream.alloc_zeros::<f64>(len.max(1)).map_err(err)?, &stream)) };
        let zeros = |len: usize| -> Result<Buf<f32>, GpuError> { Ok(Buf::new(stream.alloc_zeros::<f32>(len.max(1)).map_err(err)?, &stream)) };
        Ok(Self {
            lt,
            kernels,
            cfg,
            total: layout.total,
            direction: zeros(area)?,
            work: zeros(area)?,
            mixed: zeros(area)?,
            gram: zeros(side * side)?,
            square: zeros(side * side)?,
            poly: zeros(side * side)?,
            partial: zeros64(layout.total.div_ceil(NORM_CHUNK))?,
            sums: zeros64(2)?,
            factor: zeros(1)?,
            tensors,
            stream,
        })
    }

    fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
        launch(&self.stream, &self.kernels[name], cfg, args)
    }

    /// Writes the sum of squares of `x[0..n)` into `sums[slot]`.
    fn sumsq(&self, x: u64, n: usize, slot: usize) -> Result<(), GpuError> {
        let chunks = n.div_ceil(NORM_CHUNK).max(1);
        let blocks = LaunchConfig { grid_dim: (chunks as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 };
        self.launch("sumsq_partial", blocks, &[A::P(x), long(n), long(NORM_CHUNK), A::P(self.partial.ptr)])?;
        let one = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 };
        self.launch("sum_final", one, &[A::P(self.partial.ptr), int(chunks), A::P(self.sums.at(slot))])
    }

    /// One FP32 product `D[m×n] = op(A)·B`, densely packed.
    fn product(&self, (m, n, k): (usize, usize, usize), tb: bool, a: u64, b: u64, d: u64) -> Result<(), GpuError> {
        let g = Gemm { input: Elem::F32, ..Gemm::new(m, n, k, false, tb) };
        // SAFETY: every operand is a scratch buffer of at least the shape `g`
        // describes (sized for the largest matrix in `new`).
        unsafe { self.lt.run(g, Operands { a, b, d, ..Default::default() }) }
    }

    /// Newton–Schulz iterations on `work` (`r × c`, `r ≤ c`), normalized first.
    fn orthogonalize(&self, r: usize, c: usize) -> Result<(), GpuError> {
        let [a, b, cc] = NEWTON_SCHULZ.map(|v| v as f32);
        self.sumsq(self.work.ptr, r * c, 1)?;
        self.launch("divide_by_norm", grid(r * c), &[A::P(self.work.ptr), long(r * c), A::P(self.sums.at(1))])?;
        for _ in 0..self.cfg.newton_schulz_steps {
            self.product((r, r, c), true, self.work.ptr, self.work.ptr, self.gram.ptr)?;
            self.product((r, r, r), false, self.gram.ptr, self.gram.ptr, self.square.ptr)?;
            self.launch("quintic_poly", grid(r * r), &[A::P(self.gram.ptr), A::P(self.square.ptr), long(r * r), A::F(b), A::F(cc), A::P(self.poly.ptr)])?;
            self.product((r, c, r), false, self.poly.ptr, self.work.ptr, self.mixed.ptr)?;
            self.launch("scale_add", grid(r * c), &[A::P(self.work.ptr), A::P(self.mixed.ptr), long(r * c), A::F(a)])?;
        }
        Ok(())
    }

    /// Queues one update of `params`, `m` and `v` from `grad` at learning
    /// rate `lr`, with AdamW bias correction for `step` (the number of
    /// earlier updates), and returns the pre-clip gradient norm
    /// (synchronizes the stream). Matches [`crate::backbone::update`].
    ///
    /// # Safety
    /// `params`, `grad`, `m` and `v` must address live FP32 device buffers
    /// of the layout's total length on this engine's stream.
    pub unsafe fn run(&self, params: u64, grad: u64, m: u64, v: u64, step: u64, lr: f32) -> Result<f64, GpuError> {
        let c = self.cfg;
        self.sumsq(grad, self.total, 0)?;
        let one = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
        self.launch("clip_factor", one, &[A::P(self.sums.ptr), A::F(c.grad_clip), A::P(self.factor.ptr)])?;
        let t = (step + 1) as i32;
        let (bc1, bc2) = (1.0 - c.beta1.powi(t), 1.0 - c.beta2.powi(t));
        let at = |base: u64, offset: usize| base + 4 * offset as u64;
        for t in &self.tensors {
            let (p, g, mo, vo, n) = (at(params, t.offset), at(grad, t.offset), at(m, t.offset), at(v, t.offset), t.len);
            match t.rule {
                Rule::Muon { rows, cols } => {
                    // A wide matrix is orthogonalized in place in `work`; a
                    // tall one through its transpose.
                    let wide = rows <= cols;
                    let target = if wide { self.work.ptr } else { self.direction.ptr };
                    self.launch("muon_momentum", grid(n), &[A::P(g), A::P(mo), A::P(target), long(n), A::P(self.factor.ptr), A::F(c.momentum)])?;
                    if !wide {
                        self.launch("transpose", grid(n), &[A::P(self.direction.ptr), int(rows), int(cols), A::P(self.work.ptr)])?;
                    }
                    let (r, cl) = (rows.min(cols), rows.max(cols));
                    self.orthogonalize(r, cl)?;
                    let update = if wide {
                        self.work.ptr
                    } else {
                        self.launch("transpose", grid(n), &[A::P(self.work.ptr), int(cols), int(rows), A::P(self.direction.ptr)])?;
                        self.direction.ptr
                    };
                    let scale = 0.2 * (cl as f32).sqrt();
                    self.launch("muon_apply", grid(n), &[A::P(p), A::P(update), long(n), A::F(lr), A::F(scale), A::F(c.weight_decay)])?;
                }
                Rule::AdamW { decay } => {
                    let wd = if decay { c.weight_decay } else { 0.0 };
                    let args = [A::P(p), A::P(g), A::P(mo), A::P(vo), long(n), A::P(self.factor.ptr), A::F(lr), A::F(c.beta1), A::F(c.beta2), A::F(bc1), A::F(bc2), A::F(c.eps), A::F(wd)];
                    self.launch("adamw_apply", grid(n), &args)?;
                }
            }
        }
        let sums = self.stream.clone_dtoh(&self.sums._slice).map_err(err)?;
        Ok(sums[0].sqrt())
    }
}
