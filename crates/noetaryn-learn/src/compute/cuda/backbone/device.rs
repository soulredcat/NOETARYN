// SPDX-License-Identifier: Apache-2.0
//! The engine's device: one stream, its kernels and cuBLASLt, zeroed
//! allocations, and the FP32 products every sublayer is built from. A
//! parameter gradient that a row kernel writes per row is summed over the
//! rows by a product with a vector of ones, so every reduction has a fixed
//! order. In profiling mode events on the stream time every launch.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cudarc::driver::sys::{CUevent_flags, CUfunction_attribute};
use cudarc::driver::{result as drv, CudaEvent, CudaFunction, CudaStream, LaunchConfig};

use super::super::blas::{Elem, Gemm, Lt, Operands};
use super::super::{compile, err, grid, launch, long, per_row, Buf, GpuError, A, BLOCK};

const KERNELS: [(&str, &[&str]); 5] = [
    (include_str!("kernels/rows.cu"), &["gather_rows", "scatter_rows", "norm_forward", "norm_backward", "mix_forward", "mix_backward", "add3", "add_into", "gate_forward", "gate_backward", "swiglu_forward", "swiglu_backward", "halt_forward", "halt_backward", "objective", "freeze_rows", "halt_update", "exit_readout"]),
    (include_str!("kernels/attend.cu"), &["rope", "scores", "softmax_rows", "attend_values", "attend_dprob", "softmax_backward_rows", "attend_dq", "attend_dkv"]),
    (include_str!("kernels/delta.cu"), &["conv_forward", "conv_dx", "conv_dw", "act_forward", "act_backward", "decay_forward", "decay_backward", "group_sum"]),
    (concat!(include_str!("kernels/chunk.cuh"), include_str!("kernels/chunk_forward.cu")), &["chunk_prepare", "chunk_states", "chunk_outputs"]),
    (concat!(include_str!("kernels/chunk.cuh"), include_str!("kernels/chunk_adjoint.cu")), &["chunk_adjoint_states", "chunk_adjoint"]),
];

pub(super) struct Dev {
    pub stream: Arc<CudaStream>,
    lt: Lt,
    kernels: HashMap<&'static str, CudaFunction>,
    ones: Buf<f32>,
    pub bytes: u64,
    /// Every launch while profiling: its kernel or product shape and the
    /// events recorded around it.
    profile: Option<RefCell<Vec<(String, CudaEvent, CudaEvent)>>>,
}

impl Dev {
    /// Compiles the kernels; `ones` bounds the rows of a column sum.
    pub fn new(stream: Arc<CudaStream>, ones: usize) -> Result<Self, GpuError> {
        let kernels = compile(stream.context(), &KERNELS, &[])?;
        let lt = Lt::new(stream.clone())?;
        let ones = Buf::new(stream.clone_htod(&vec![1f32; ones.max(1)]).map_err(err)?, &stream);
        Ok(Self { stream, lt, kernels, ones, bytes: 0, profile: None })
    }

    /// Times every later launch on the GPU, by events recorded before and
    /// after it; the launches stay asynchronous.
    pub fn profiling(&mut self) {
        self.profile = Some(RefCell::default());
    }

    /// Launches and GPU seconds per kernel or product shape while profiling.
    pub fn profile(&self) -> Result<Vec<(String, u64, f64)>, GpuError> {
        let Some(profile) = &self.profile else { return Ok(Vec::new()) };
        self.stream.synchronize().map_err(err)?;
        let launches = profile.borrow();
        let mut by: BTreeMap<&str, (u64, f64)> = BTreeMap::new();
        for (name, start, end) in launches.iter() {
            let seconds = f64::from(start.elapsed_ms(end).map_err(err)?) / 1e3;
            let entry = by.entry(name).or_default();
            *entry = (entry.0 + 1, entry.1 + seconds);
        }
        Ok(by.into_iter().map(|(name, (n, s))| (name.to_owned(), n, s)).collect())
    }

    /// Registers and spilled local bytes per thread of a kernel, or `None`
    /// for a name that is no kernel of the engine (a product shape).
    pub fn resources(&self, name: &str) -> Result<Option<(i32, i32)>, GpuError> {
        let Some(f) = self.kernels.get(name) else { return Ok(None) };
        let local = f.get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).map_err(err)?;
        Ok(Some((f.num_regs().map_err(err)?, local)))
    }

    fn timed(&self, name: impl FnOnce() -> String, run: impl FnOnce() -> Result<(), GpuError>) -> Result<(), GpuError> {
        let Some(profile) = &self.profile else { return run() };
        let event = || self.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).map_err(err);
        let start = event()?;
        run()?;
        let end = event()?;
        profile.borrow_mut().push((name(), start, end));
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

    /// A kernel with one warp per row (kernels/rows.cu): eight rows per
    /// block, the row count appended as its last argument.
    pub fn warp_rows(&self, name: &str, rows: usize, args: &[A]) -> Result<(), GpuError> {
        let per = BLOCK as usize / 32;
        let cfg = LaunchConfig { grid_dim: (rows.div_ceil(per) as u32, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 };
        self.launch(name, cfg, &[args, &[long(rows)]].concat())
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
