// SPDX-License-Identifier: Apache-2.0
//! cuBLASLt products against FP64 host products of the same BF16 inputs.

use std::fs;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};

use super::*;
use crate::support::worst::max_error;
use crate::compute::cpu::kernels::{gelu, gelu_grad};
use crate::compute::cuda::{device_lock, libraries_present};
use crate::support::rng::Rng;

/// FP32 → BF16 bits, round to nearest even (finite inputs).
fn bits(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

fn value(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

struct Dev {
    stream: Arc<CudaStream>,
    lt: Lt,
}

fn device() -> Option<Dev> {
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return None;
    }
    let stream = CudaContext::new(0).ok()?.default_stream();
    let lt = Lt::new(stream.clone()).expect("cuBLASLt handle");
    Some(Dev { stream, lt })
}

impl Dev {
    fn bf16(&self, host: &[f32]) -> (CudaSlice<u16>, Vec<f32>) {
        let b: Vec<u16> = host.iter().map(|&x| bits(x)).collect();
        (self.stream.clone_htod(&b).unwrap(), b.iter().map(|&x| value(x)).collect())
    }
    fn ptr<T>(&self, s: &CudaSlice<T>) -> u64 {
        s.device_ptr(&self.stream).0
    }
    fn f32s(&self, s: &CudaSlice<f32>) -> Vec<f32> {
        self.stream.clone_dtoh(s).unwrap()
    }
    fn bf16s(&self, s: &CudaSlice<u16>) -> Vec<f32> {
        self.stream.clone_dtoh(s).unwrap().into_iter().map(value).collect()
    }
}

fn random(rng: &mut Rng, len: usize) -> Vec<f32> {
    (0..len).map(|_| (2.0 * rng.f64() - 1.0) as f32).collect()
}

/// Row-major `op(A)·op(B)` in FP64.
fn product(g: &Gemm, a: &[f32], b: &[f32]) -> Vec<f64> {
    let at = |i: usize, p: usize| f64::from(if g.ta { a[p * g.lda + i] } else { a[i * g.lda + p] });
    let bt = |p: usize, j: usize| f64::from(if g.tb { b[j * g.ldb + p] } else { b[p * g.ldb + j] });
    (0..g.m * g.n).map(|e| (0..g.k).map(|p| at(e / g.n, p) * bt(p, e % g.n)).sum()).collect()
}

fn max_rel(got: &[f32], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0f64, |s, w| s.max(w.abs())).max(1e-30);
    max_error(got.iter().zip(want).map(|(g, w)| (f64::from(*g) - w).abs() / scale))
}

#[test]
fn products_of_every_orientation_match_f64() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(1, "lt-orientation");
    for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
        let g = Gemm::new(96, 80, 64, ta, tb);
        let (a, ah) = dev.bf16(&random(&mut rng, g.m * g.k));
        let (b, bh) = dev.bf16(&random(&mut rng, g.k * g.n));
        let d = dev.stream.alloc_zeros::<f32>(g.m * g.n).unwrap();
        // SAFETY: a, b and d hold the operands at the shapes of `g`.
        unsafe { dev.lt.run(g, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), ..Default::default() }) }.unwrap();
        let err = max_rel(&dev.f32s(&d), &product(&g, &ah, &bh));
        assert!(err < 1e-5, "ta {ta} tb {tb}: error {err}");
    }
}

#[test]
fn bias_epilogues_add_the_bias_in_both_output_types() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(2, "lt-bias");
    let g16 = Gemm { out: Elem::Bf16, epilogue: Epilogue::Bias, ..Gemm::new(64, 96, 128, false, false) };
    let (a, ah) = dev.bf16(&random(&mut rng, 64 * 128));
    let (b, bh) = dev.bf16(&random(&mut rng, 128 * 96));
    let (bias16, biash) = dev.bf16(&random(&mut rng, 96));
    let d16 = dev.stream.alloc_zeros::<u16>(64 * 96).unwrap();
    // SAFETY: operands match `g16`.
    unsafe { dev.lt.run(g16, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d16), bias: dev.ptr(&bias16), ..Default::default() }) }.unwrap();
    let want: Vec<f64> = product(&g16, &ah, &bh).iter().enumerate().map(|(e, v)| v + f64::from(biash[e % 96])).collect();
    assert!(max_rel(&dev.bf16s(&d16), &want) < 8e-3);

    // FP32 result accumulated onto D, with an FP32 bias: D = D0 + A·B + bias.
    let g32 = Gemm { out: Elem::F32, accumulate: true, ..g16 };
    let d0 = random(&mut rng, 64 * 96);
    let bias32h = random(&mut rng, 96);
    let d32 = dev.stream.clone_htod(&d0).unwrap();
    let bias32 = dev.stream.clone_htod(&bias32h).unwrap();
    // SAFETY: operands match `g32`.
    unsafe { dev.lt.run(g32, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d32), bias: dev.ptr(&bias32), ..Default::default() }) }.unwrap();
    let want: Vec<f64> = product(&g32, &ah, &bh).iter().enumerate().map(|(e, v)| v + f64::from(d0[e]) + f64::from(bias32h[e % 96])).collect();
    assert!(max_rel(&dev.f32s(&d32), &want) < 1e-5);
}

#[test]
fn gelu_epilogues_match_the_reference_activation_and_derivative() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(3, "lt-gelu");
    let (m, n, k) = (64, 128, 96);
    let fwd = Gemm { out: Elem::Bf16, epilogue: Epilogue::GeluAuxBias, ..Gemm::new(m, n, k, false, false) };
    let (a, ah) = dev.bf16(&random(&mut rng, m * k));
    let (b, bh) = dev.bf16(&random(&mut rng, k * n));
    let (bias, biash) = dev.bf16(&random(&mut rng, n));
    let d = dev.stream.alloc_zeros::<u16>(m * n).unwrap();
    let aux = dev.stream.alloc_zeros::<u16>(m * n).unwrap();
    // SAFETY: operands match `fwd`; aux holds the m×n pre-activation.
    unsafe { dev.lt.run(fwd, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), bias: dev.ptr(&bias), aux: dev.ptr(&aux), ..Default::default() }) }.unwrap();
    let pre: Vec<f64> = product(&fwd, &ah, &bh).iter().enumerate().map(|(e, v)| v + f64::from(biash[e % n])).collect();
    assert!(max_rel(&dev.bf16s(&aux), &pre) < 8e-3, "pre-activation");
    let act: Vec<f64> = pre.iter().map(|&u| f64::from(gelu(u as f32))).collect();
    assert!(max_rel(&dev.bf16s(&d), &act) < 1e-2, "activation");

    // Backward through the activation: D = (A·B) ∘ gelu'(aux).
    let bwd = Gemm { out: Elem::Bf16, epilogue: Epilogue::DGelu, ..Gemm::new(m, n, k, false, false) };
    // SAFETY: operands match `bwd`; aux is the pre-activation stored above.
    unsafe { dev.lt.run(bwd, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), aux: dev.ptr(&aux), ..Default::default() }) }.unwrap();
    let auxh = dev.bf16s(&aux);
    let dpre: Vec<f64> = product(&bwd, &ah, &bh).iter().zip(&auxh).map(|(v, &u)| v * f64::from(gelu_grad(u))).collect();
    assert!(max_rel(&dev.bf16s(&d), &dpre) < 1e-2, "activation gradient");
}

#[test]
fn weight_gradients_fuse_the_bias_gradient() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(4, "lt-bgrad");
    // gW[in×out] = Xᵀ·dY with X rows×in and dY rows×out; gb = Σ_rows dY.
    let (rows, inp, out) = (256, 64, 96);
    let g = Gemm { epilogue: Epilogue::BiasGradOfB, ..Gemm::new(inp, out, rows, true, false) };
    let (x, xh) = dev.bf16(&random(&mut rng, rows * inp));
    let (dy, dyh) = dev.bf16(&random(&mut rng, rows * out));
    let gw = dev.stream.alloc_zeros::<f32>(inp * out).unwrap();
    let gb = dev.stream.alloc_zeros::<f32>(out).unwrap();
    // SAFETY: operands match `g`.
    unsafe { dev.lt.run(g, Operands { a: dev.ptr(&x), b: dev.ptr(&dy), d: dev.ptr(&gw), bias: dev.ptr(&gb), ..Default::default() }) }.unwrap();
    assert!(max_rel(&dev.f32s(&gw), &product(&g, &xh, &dyh)) < 1e-5);
    let colsum: Vec<f64> = (0..out).map(|j| (0..rows).map(|r| f64::from(dyh[r * out + j])).sum()).collect();
    assert!(max_rel(&dev.f32s(&gb), &colsum) < 1e-5);
}

#[test]
fn products_are_bitwise_reproducible() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(5, "lt-determinism");
    let (rows, inp, out) = (4096, 768, 2304);
    let g = Gemm { epilogue: Epilogue::BiasGradOfB, ..Gemm::new(inp, out, rows, true, false) };
    let (x, _) = dev.bf16(&random(&mut rng, rows * inp));
    let (dy, _) = dev.bf16(&random(&mut rng, rows * out));
    let run = || {
        let gw = dev.stream.alloc_zeros::<f32>(inp * out).unwrap();
        let gb = dev.stream.alloc_zeros::<f32>(out).unwrap();
        // SAFETY: operands match `g`.
        unsafe { dev.lt.run(g, Operands { a: dev.ptr(&x), b: dev.ptr(&dy), d: dev.ptr(&gw), bias: dev.ptr(&gb), ..Default::default() }) }.unwrap();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        (bits(dev.f32s(&gw)), bits(dev.f32s(&gb)))
    };
    assert!(run() == run(), "two runs of the same product differ");
}

#[test]
fn strided_operands_and_a_separate_summand() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(6, "lt-strided");
    // D = C + op(A)·B + bias with A stored k×lda (lda > m, as for a padded
    // vocabulary) and C a different buffer from D; both FP32.
    let (m, n, k, lda) = (40, 48, 64, 56);
    let g = Gemm { lda, accumulate: true, epilogue: Epilogue::Bias, ..Gemm::new(m, n, k, true, false) };
    let (a, ah) = dev.bf16(&random(&mut rng, k * lda));
    let (b, bh) = dev.bf16(&random(&mut rng, k * n));
    let (ch, biash) = (random(&mut rng, m * n), random(&mut rng, n));
    let (c, bias) = (dev.stream.clone_htod(&ch).unwrap(), dev.stream.clone_htod(&biash).unwrap());
    let d = dev.stream.alloc_zeros::<f32>(m * n).unwrap();
    // SAFETY: operands match `g`.
    unsafe { dev.lt.run(g, Operands { a: dev.ptr(&a), b: dev.ptr(&b), c: dev.ptr(&c), d: dev.ptr(&d), bias: dev.ptr(&bias), aux: 0 }) }.unwrap();
    let want: Vec<f64> = product(&g, &ah, &bh).iter().enumerate().map(|(e, v)| v + f64::from(ch[e]) + f64::from(biash[e % n])).collect();
    assert!(max_rel(&dev.f32s(&d), &want) < 1e-5);
    assert_eq!(dev.f32s(&c), ch, "the summand is read, not written");
}

#[test]
fn fp32_operands_multiply_at_full_precision_with_fused_bias_and_gelu() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(7, "lt-fp32");
    // Logits-like shape: B used transposed, an odd n written at a padded row stride.
    let (m, n, k, ldd) = (40, 257, 96, 260);
    let (ah, bh, biash) = (random(&mut rng, m * k), random(&mut rng, n * k), random(&mut rng, n));
    let (a, b, bias) = (dev.stream.clone_htod(&ah).unwrap(), dev.stream.clone_htod(&bh).unwrap(), dev.stream.clone_htod(&biash).unwrap());
    let d = dev.stream.alloc_zeros::<f32>(m * ldd).unwrap();
    for epilogue in [Epilogue::Bias, Epilogue::GeluBias] {
        let g = Gemm { ldd, input: Elem::F32, epilogue, ..Gemm::new(m, n, k, false, true) };
        // SAFETY: operands match `g`; d holds m rows of ldd elements.
        unsafe { dev.lt.run(g, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), bias: dev.ptr(&bias), ..Default::default() }) }.unwrap();
        let got: Vec<f32> = dev.f32s(&d).chunks(ldd).flat_map(|r| r[..n].to_vec()).collect();
        let pre = product(&g, &ah, &bh).into_iter().enumerate().map(|(e, v)| v + f64::from(biash[e % n]));
        let want: Vec<f64> = pre.map(|u| if epilogue == Epilogue::Bias { u } else { f64::from(gelu(u as f32)) }).collect();
        // TF32 would err by about 1e-3.
        let e = max_rel(&got, &want);
        assert!(e < 2e-6, "{epilogue:?}: error {e}");
    }
}

/// FP32 operands of [`Elem::F32AsBf16`] multiply as their BF16 values
/// rounded to nearest even: the product agrees with the FP64 product of the
/// rounded operands to FP32 accumulation, and differs from that of the
/// unrounded ones by BF16's roundoff (TF32 would be ten times closer).
#[test]
fn fp32_operands_rounded_to_bf16_multiply_as_their_rounded_values() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let mut rng = Rng::stream(8, "lt-fast-bf16");
    let round = |v: &[f32]| v.iter().map(|&x| value(bits(x))).collect::<Vec<f32>>();
    for (ta, tb, accumulate) in [(false, false, false), (false, true, true), (true, false, true)] {
        let g = Gemm { input: Elem::F32AsBf16, accumulate, ..Gemm::new(96, 80, 64, ta, tb) };
        let (ah, bh, ch) = (random(&mut rng, g.m * g.k), random(&mut rng, g.k * g.n), random(&mut rng, g.m * g.n));
        let (a, b, d) = (dev.stream.clone_htod(&ah).unwrap(), dev.stream.clone_htod(&bh).unwrap(), dev.stream.clone_htod(&ch).unwrap());
        // SAFETY: a, b and d hold FP32 operands at the shapes of `g`.
        unsafe { dev.lt.run(g, Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), ..Default::default() }) }.unwrap();
        let summand = |p: Vec<f64>| p.into_iter().zip(&ch).map(|(v, c)| v + if accumulate { f64::from(*c) } else { 0.0 }).collect::<Vec<f64>>();
        let got = dev.f32s(&d);
        let rounded = max_rel(&got, &summand(product(&g, &round(&ah), &round(&bh))));
        let unrounded = max_rel(&got, &summand(product(&g, &ah, &bh)));
        assert!(rounded < 1e-5, "ta {ta} tb {tb}: {rounded} from the product of the rounded operands");
        assert!(unrounded > 1e-4, "ta {ta} tb {tb}: {unrounded} from the unrounded product, below BF16's roundoff");
    }
    let bad = Gemm { out: Elem::F32AsBf16, ..Gemm::new(8, 8, 8, false, false) };
    let d = dev.stream.alloc_zeros::<f32>(64).unwrap();
    // SAFETY: the plan is refused before any operand is read.
    assert!(unsafe { dev.lt.run(bad, Operands { a: dev.ptr(&d), b: dev.ptr(&d), d: dev.ptr(&d), ..Default::default() }) }.is_err());
}

/// A measured handle keeps what an accumulating product adds to, records
/// its choice once, and every handle that reads the table (in this process,
/// or from the file afresh) issues the same algorithm.
#[test]
fn measured_algorithms_keep_the_summand_and_are_reused_bitwise() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let dir = std::env::temp_dir().join(format!("noetaryn-lt-{}", std::process::id()));
    let copy = dir.join("copy");
    let mut rng = Rng::stream(7, "lt-measured");
    let g = Gemm { accumulate: true, epilogue: Epilogue::Bias, ..Gemm::new(384, 256, 512, false, false) };
    let (a, ah) = dev.bf16(&random(&mut rng, g.m * g.k));
    let (b, bh) = dev.bf16(&random(&mut rng, g.k * g.n));
    let bias_h = random(&mut rng, g.n);
    let bias = dev.stream.clone_htod(&bias_h).unwrap();
    let d0 = random(&mut rng, g.m * g.n);
    let run = |lt: &Lt| {
        let d = dev.stream.clone_htod(&d0).unwrap();
        let ops = Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), bias: dev.ptr(&bias), ..Operands::default() };
        // SAFETY: a, b, d and bias hold the operands at the shapes of `g`.
        unsafe { lt.run(g, ops) }.unwrap();
        dev.f32s(&d)
    };
    let first = run(&Lt::measured(dev.stream.clone(), Some(&dir)).unwrap());
    let want: Vec<f64> = product(&g, &ah, &bh).iter().enumerate().map(|(e, p)| p + f64::from(bias_h[e % g.n]) + f64::from(d0[e])).collect();
    let rel = max_rel(&first, &want);
    assert!(rel < 1e-5, "measured accumulation off by {rel:e}");
    let tables: Vec<_> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_file()).collect();
    assert_eq!(tables.len(), 1, "one table per device and library version");
    let text = fs::read_to_string(&tables[0]).unwrap();
    assert_eq!(text.lines().filter(|l| !l.starts_with('#')).count(), 1, "{text}");
    let copied = copy.join(tables[0].file_name().unwrap());
    fs::create_dir_all(&copy).unwrap();
    fs::copy(&tables[0], &copied).unwrap();
    for lt in [Lt::measured(dev.stream.clone(), Some(&dir)).unwrap(), Lt::measured(dev.stream.clone(), Some(&copy)).unwrap()] {
        assert!(run(&lt) == first, "a recorded algorithm is reused bitwise");
    }
    assert_eq!(fs::read_to_string(&copied).unwrap(), text, "a recorded product is not measured again");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn recorded_qkv_bias_algorithm_reopens_a_read_only_table() {
    let _device = device_lock();
    let Some(dev) = device() else { return };
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("measured");
    let g = Gemm { out: Elem::Bf16, epilogue: Epilogue::Bias, ..Gemm::new(1024, 2304, 768, false, false) };
    let mut rng = Rng::stream(41, "lt-qkv-reopen");
    let (a, ah) = dev.bf16(&random(&mut rng, g.m * g.k));
    let (b, bh) = dev.bf16(&random(&mut rng, g.k * g.n));
    let (bias, bias_h) = dev.bf16(&random(&mut rng, g.n));
    let run = |dir: &std::path::Path| {
        let lt = Lt::measured(dev.stream.clone(), Some(dir)).unwrap();
        let d = dev.stream.alloc_zeros::<u16>(g.m * g.n).unwrap();
        let ops = Operands { a: dev.ptr(&a), b: dev.ptr(&b), d: dev.ptr(&d), bias: dev.ptr(&bias), ..Operands::default() };
        // SAFETY: all operands hold the exact shapes and types of g.
        unsafe { lt.run(g, ops) }.unwrap();
        dev.bf16s(&d)
    };
    let first = run(&dir);
    let first_row = product(&Gemm { m: 1, ..g }, &ah[..g.k], &bh);
    let want: Vec<_> = first_row.iter().zip(&bias_h).map(|(x, b)| x + f64::from(*b)).collect();
    assert!(max_rel(&first[..g.n], &want) < 8e-3);
    let table = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
    let text = fs::read(&table).unwrap();
    for index in 0..3 {
        let reopened = root.path().join(format!("reopened-{index}"));
        fs::create_dir(&reopened).unwrap();
        let path = reopened.join(table.file_name().unwrap());
        fs::write(&path, &text).unwrap();
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&path, perms).unwrap();
        assert_eq!(run(&reopened), first);
        assert_eq!(fs::read(&path).unwrap(), text);
    }
}
