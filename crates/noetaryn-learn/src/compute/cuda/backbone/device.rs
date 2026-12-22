// SPDX-License-Identifier: Apache-2.0
//! The engine's device: one stream, its kernels and cuBLASLt, zeroed
//! allocations, and the FP32 products every sublayer is built from. A
//! parameter gradient that a row kernel writes per row is summed over the
//! rows by a product with a vector of ones, so every reduction has a fixed
//! order.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{result as drv, CudaFunction, CudaStream, LaunchConfig};

use super::super::blas::{Elem, Gemm, Lt, Operands};
use super::super::{compile, err, grid, launch, per_row, Buf, GpuError, A};

const KERNELS: [(&str, &[&str]); 3] = [
    (include_str!("kernels/rows.cu"), &["gather_rows", "scatter_rows", "norm_forward", "norm_backward", "mix_forward", "mix_backward", "add3", "add_into", "gate_forward", "gate_backward", "swiglu_forward", "swiglu_backward", "halt_forward", "halt_backward", "objective", "freeze_rows", "halt_update", "exit_readout"]),
    (include_str!("kernels/attend.cu"), &["rope", "scores", "softmax_rows", "attend_values", "attend_dprob", "softmax_backward_rows", "attend_dq", "attend_dkv"]),
    (include_str!("kernels/delta.cu"), &["conv_forward", "conv_backward", "act_forward", "act_backward", "decay_forward", "decay_backward", "group_sum", "recur_forward", "recur_backward", "recur_reduce"]),
];

pub(super) struct Dev {
    pub stream: Arc<CudaStream>,
    lt: Lt,
    kernels: HashMap<&'static str, CudaFunction>,
    ones: Buf<f32>,
    pub bytes: u64,
}

impl Dev {
    /// Compiles the kernels; `ones` bounds the rows of a column sum.
    pub fn new(stream: Arc<CudaStream>, ones: usize) -> Result<Self, GpuError> {
        let kernels = compile(stream.context(), &KERNELS, &[])?;
        let lt = Lt::new(stream.clone())?;
        let ones = Buf::new(stream.clone_htod(&vec![1f32; ones.max(1)]).map_err(err)?, &stream);
        Ok(Self { stream, lt, kernels, ones, bytes: 0 })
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
        launch(&self.stream, &self.kernels[name], cfg, args)
    }

    /// An elementwise kernel over `n` elements (grid-stride).
    pub fn each(&self, name: &str, n: usize, args: &[A]) -> Result<(), GpuError> {
        self.launch(name, grid(n), args)
    }

    /// A kernel with one block per row.
    pub fn rows(&self, name: &str, rows: usize, args: &[A]) -> Result<(), GpuError> {
        self.launch(name, per_row(rows), args)
    }

    fn gemm(&self, g: Gemm, a: u64, b: u64, d: u64) -> Result<(), GpuError> {
        let g = Gemm { input: Elem::F32, ..g };
        // SAFETY: the engine passes buffers holding the shapes `g` describes.
        unsafe { self.lt.run(g, Operands { a, b, d, ..Default::default() }) }
    }

    /// `y (+)= x W` for `x` of `rows × k` and `W` of `k × n`.
    pub fn mm(&self, (rows, k, n): (usize, usize, usize), x: u64, w: u64, y: u64, accumulate: bool) -> Result<(), GpuError> {
        self.gemm(Gemm { accumulate, ..Gemm::new(rows, n, k, false, false) }, x, w, y)
    }

    /// `dx (+)= dy Wᵀ`: the input gradient of [`Dev::mm`].
    pub fn mm_dx(&self, (rows, k, n): (usize, usize, usize), dy: u64, w: u64, dx: u64, accumulate: bool) -> Result<(), GpuError> {
        self.gemm(Gemm { accumulate, ..Gemm::new(rows, k, n, false, true) }, dy, w, dx)
    }

    /// `dW += xᵀ dy`: the weight gradient of [`Dev::mm`].
    pub fn mm_dw(&self, (rows, k, n): (usize, usize, usize), x: u64, dy: u64, dw: u64) -> Result<(), GpuError> {
        self.gemm(Gemm { accumulate: true, ..Gemm::new(k, n, rows, true, false) }, x, dy, dw)
    }

    /// `out[0..n) += Σ_r weight_r · m[r, :]` over `rows` rows (weights 1
    /// when `weights` is `None`).
    pub fn colsum(&self, rows: usize, n: usize, m: u64, out: u64, weights: Option<u64>) -> Result<(), GpuError> {
        self.gemm(Gemm { accumulate: true, ..Gemm::new(1, n, rows, true, false) }, weights.unwrap_or(self.ones.ptr), m, out)
    }
}
