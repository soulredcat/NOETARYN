// SPDX-License-Identifier: Apache-2.0
//! The engine's device: one stream, its kernels and cuBLASLt, zeroed
//! allocations, and the FP32 products every sublayer is built from. A
//! parameter gradient that a row kernel writes per row is summed over the
//! rows by a product with a vector of ones, so every reduction has a fixed
//! order. In profiling mode every launch is synchronized and timed.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{result as drv, CudaFunction, CudaStream, LaunchConfig};

use super::super::blas::{Elem, Gemm, Lt, Operands};
use super::super::{compile, err, grid, launch, per_row, Buf, GpuError, A};

const KERNELS: [(&str, &[&str]); 3] = [
    (include_str!("kernels/rows.cu"), &["gather_rows", "scatter_rows", "norm_forward", "norm_backward", "mix_forward", "mix_backward", "add3", "add_into", "gate_forward", "gate_backward", "swiglu_forward", "swiglu_backward", "halt_forward", "halt_backward", "objective", "freeze_rows", "halt_update", "exit_readout"]),
    (include_str!("kernels/attend.cu"), &["rope", "scores", "softmax_rows", "attend_values", "attend_dprob", "softmax_backward_rows", "attend_dq", "attend_dkv"]),
    (include_str!("kernels/delta.cu"), &["conv_forward", "conv_backward", "act_forward", "act_backward", "decay_forward", "decay_backward", "group_sum", "recur_scan", "recur_adjoint"]),
];

pub(super) struct Dev {
    pub stream: Arc<CudaStream>,
    lt: Lt,
    kernels: HashMap<&'static str, CudaFunction>,
    ones: Buf<f32>,
    pub bytes: u64,
    /// Per kernel or product shape: launches and seconds, when profiling.
    profile: Option<RefCell<BTreeMap<String, (u64, f64)>>>,
}

impl Dev {
    /// Compiles the kernels; `ones` bounds the rows of a column sum.
    pub fn new(stream: Arc<CudaStream>, ones: usize) -> Result<Self, GpuError> {
        let kernels = compile(stream.context(), &KERNELS, &[])?;
        let lt = Lt::new(stream.clone())?;
        let ones = Buf::new(stream.clone_htod(&vec![1f32; ones.max(1)]).map_err(err)?, &stream);
        Ok(Self { stream, lt, kernels, ones, bytes: 0, profile: None })
    }

    /// Times every later launch. Each is synchronized, so the times are
    /// exclusive and the pass runs slower than unprofiled.
    pub fn profiling(&mut self) {
        self.profile = Some(RefCell::default());
    }

    /// Launches and seconds per kernel or product shape while profiling.
    pub fn profile(&self) -> Vec<(String, u64, f64)> {
        self.profile.as_ref().map_or_else(Vec::new, |p| p.borrow().iter().map(|(name, &(n, s))| (name.clone(), n, s)).collect())
    }

    fn timed(&self, name: impl FnOnce() -> String, run: impl FnOnce() -> Result<(), GpuError>) -> Result<(), GpuError> {
        let Some(profile) = &self.profile else { return run() };
        self.stream.synchronize().map_err(err)?;
        let start = Instant::now();
        run()?;
        self.stream.synchronize().map_err(err)?;
        let mut profile = profile.borrow_mut();
        let entry = profile.entry(name()).or_default();
        *entry = (entry.0 + 1, entry.1 + start.elapsed().as_secs_f64());
        Ok(())
    }

    /// A zeroed FP32 buffer of `len` elements.
    pub fn buf(&mut self, len: usize) -> Result<Buf<f32>, GpuError> {
        self.bytes += 4 * len.max(1) as u64;
        Ok(Buf::new(self.stream.alloc_zeros::<f32>(len.max(1)).map_err(err)?, &self.stream))
    }

    /// A device copy of `host`.
    pub fn upload<T: cudarc::driver::DeviceRepr>(&mut self, host: &[T]) -> Result<Buf<T>, GpuError> {
        self.bytes += std::mem::size_of_val(host) as u64;
        Ok(Buf::new(self.stream.clone_htod(host).map_err(err)?, &self.stream))
    }

    /// Overwrites `dst` with `host`.
    pub fn write<T: cudarc::driver::DeviceRepr>(&self, dst: u64, host: &[T]) -> Result<(), GpuError> {
        // SAFETY: every caller's `dst` holds at least `host.len()` elements.
        unsafe { drv::memcpy_htod_async(dst, host, self.stream.cu_stream()) }.map_err(err)
    }

    pub fn zero(&self, ptr: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: every caller's `ptr` holds at least `len` FP32 elements.
        unsafe { drv::memset_d8_async(ptr, 0, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    pub fn copy(&self, dst: u64, src: u64, len: usize) -> Result<(), GpuError> {
        // SAFETY: both ranges hold at least `len` FP32 elements.
        unsafe { drv::memcpy_dtod_async(dst, src, 4 * len, self.stream.cu_stream()) }.map_err(err)
    }

    pub fn launch(&self, name: &str, cfg: LaunchConfig, args: &[A]) -> Result<(), GpuError> {
        self.timed(|| name.to_owned(), || launch(&self.stream, &self.kernels[name], cfg, args))
    }

    /// An elementwise kernel over `n` elements (grid-stride).
    pub fn each(&self, name: &str, n: usize, args: &[A]) -> Result<(), GpuError> {
        self.launch(name, grid(n), args)
    }

    /// A kernel with one block per row.
    pub fn rows(&self, name: &str, rows: usize, args: &[A]) -> Result<(), GpuError> {
        self.launch(name, per_row(rows), args)
    }

    fn gemm(&self, label: &str, (rows, k, n): (usize, usize, usize), g: Gemm, a: u64, b: u64, d: u64) -> Result<(), GpuError> {
        let g = Gemm { input: Elem::F32, ..g };
        // SAFETY: the engine passes buffers holding the shapes `g` describes.
        self.timed(|| format!("{label} {rows}x{k}x{n}"), || unsafe { self.lt.run(g, Operands { a, b, d, ..Default::default() }) })
    }

    /// `y (+)= x W` for `x` of `rows × k` and `W` of `k × n`.
    pub fn mm(&self, (rows, k, n): (usize, usize, usize), x: u64, w: u64, y: u64, accumulate: bool) -> Result<(), GpuError> {
        self.gemm("mm", (rows, k, n), Gemm { accumulate, ..Gemm::new(rows, n, k, false, false) }, x, w, y)
    }

    /// `dx (+)= dy Wᵀ`: the input gradient of [`Dev::mm`].
    pub fn mm_dx(&self, (rows, k, n): (usize, usize, usize), dy: u64, w: u64, dx: u64, accumulate: bool) -> Result<(), GpuError> {
        self.gemm("mm_dx", (rows, k, n), Gemm { accumulate, ..Gemm::new(rows, k, n, false, true) }, dy, w, dx)
    }

    /// `dW += xᵀ dy`: the weight gradient of [`Dev::mm`].
    pub fn mm_dw(&self, (rows, k, n): (usize, usize, usize), x: u64, dy: u64, dw: u64) -> Result<(), GpuError> {
        self.gemm("mm_dw", (rows, k, n), Gemm { accumulate: true, ..Gemm::new(k, n, rows, true, false) }, x, dy, dw)
    }

    /// `out[0..n) += Σ_r weight_r · m[r, :]` over `rows` rows (weights 1
    /// when `weights` is `None`).
    pub fn colsum(&self, rows: usize, n: usize, m: u64, out: u64, weights: Option<u64>) -> Result<(), GpuError> {
        self.gemm("colsum", (rows, 1, n), Gemm { accumulate: true, ..Gemm::new(1, n, rows, true, false) }, weights.unwrap_or(self.ones.ptr), m, out)
    }
}
