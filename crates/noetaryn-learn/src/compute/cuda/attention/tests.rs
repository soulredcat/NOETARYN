// SPDX-License-Identifier: Apache-2.0
//! Attention kernels against FP64 attention of the same BF16 inputs.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};

use super::*;
use crate::compute::cuda::{device_lock, libraries_present};
use crate::support::rng::Rng;

/// FP32 → BF16 bits, round to nearest even (finite inputs).
fn bits(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

fn value(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

/// BF16 NaN: marks entries a kernel must overwrite.
const UNSET: u16 = 0xffff;

fn stream() -> Option<Arc<CudaStream>> {
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return None;
    }
    Some(CudaContext::new(0).ok()?.default_stream())
}

/// Results of one forward and backward pass: BF16 `y`, FP32 `lse`, BF16 `dqkv`.
struct Run {
    y: Vec<u16>,
    lse: Vec<f32>,
    dqkv: Vec<u16>,
}

fn run(stream: &Arc<CudaStream>, att: &Attention, s: Shape, d: usize, qkv: &[u16], dy: &[u16], holes: &[u32]) -> Run {
    let n = s.batch * s.ctx;
    let rows = s.batch * s.heads * s.ctx;
    let up = |v: &[u16]| stream.clone_htod(v).unwrap();
    let (qkv_d, dy_d, y_d, dqkv_d) = (up(qkv), up(dy), up(&vec![UNSET; n * d]), up(&vec![UNSET; n * 3 * d]));
    let (lse_d, delta_d): (CudaSlice<f32>, CudaSlice<f32>) = (stream.alloc_zeros(rows).unwrap(), stream.alloc_zeros(rows).unwrap());
    let holes_d: Option<CudaSlice<u32>> = (!holes.is_empty()).then(|| stream.clone_htod(holes).unwrap());
    let p = |b: &CudaSlice<u16>| b.device_ptr(stream).0;
    let holes = holes_d.as_ref().map_or(0, |h| h.device_ptr(stream).0);
    let x = Tensors { qkv: p(&qkv_d), holes, y: p(&y_d), lse: lse_d.device_ptr(stream).0, dy: p(&dy_d), delta: delta_d.device_ptr(stream).0, dqkv: p(&dqkv_d) };
    // SAFETY: every buffer above has the documented size for `s` and `d`.
    unsafe {
        att.forward(s, &x).unwrap();
        att.backward(s, &x).unwrap();
    }
    Run { y: stream.clone_dtoh(&y_d).unwrap(), lse: stream.clone_dtoh(&lse_d).unwrap(), dqkv: stream.clone_dtoh(&dqkv_d).unwrap() }
}

/// FP64 causal attention and its gradients: `y`, base-2 `lse` and `dqkv`;
/// query `i` of sequence `b` skips the keys of its hole when `holes` is not empty.
fn reference(s: Shape, hd: usize, qkv: &[f64], dy: &[f64], holes: &[u32]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (t, h) = (s.ctx, s.heads);
    let d = h * hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let (mut y, mut lse, mut dqkv) = (vec![0.0; s.batch * t * d], vec![0.0; s.batch * h * t], vec![0.0; s.batch * t * 3 * d]);
    for b in 0..s.batch {
        for hh in 0..h {
            let at = |i: usize, part: usize, e: usize| (b * t + i) * 3 * d + part * d + hh * hd + e;
            let dot = |x: &dyn Fn(usize) -> f64, z: &dyn Fn(usize) -> f64| (0..hd).map(|e| x(e) * z(e)).sum::<f64>();
            for i in 0..t {
                let hole = |j: usize| !holes.is_empty() && (holes[2 * (b * t + i)] as usize..holes[2 * (b * t + i) + 1] as usize).contains(&j);
                let sc: Vec<f64> = (0..=i).map(|j| if hole(j) { f64::NEG_INFINITY } else { scale * dot(&|e| qkv[at(i, 0, e)], &|e| qkv[at(j, 1, e)]) }).collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = sc.iter().map(|v| (v - m).exp()).sum();
                let p: Vec<f64> = sc.iter().map(|v| (v - m).exp() / sum).collect();
                lse[(b * h + hh) * t + i] = (m + sum.ln()) * std::f64::consts::LOG2_E;
                let yi = |e: usize| (0..=i).map(|j| p[j] * qkv[at(j, 2, e)]).sum::<f64>();
                let yrow: Vec<f64> = (0..hd).map(yi).collect();
                let gi = |e: usize| dy[(b * t + i) * d + hh * hd + e];
                let delta = dot(&gi, &|e| yrow[e]);
                for j in 0..=i {
                    let ds = p[j] * (dot(&gi, &|e| qkv[at(j, 2, e)]) - delta);
                    for e in 0..hd {
                        dqkv[at(i, 0, e)] += scale * ds * qkv[at(j, 1, e)];
                        dqkv[at(j, 1, e)] += scale * ds * qkv[at(i, 0, e)];
                        dqkv[at(j, 2, e)] += p[j] * gi(e);
                    }
                }
                y[(b * t + i) * d + hh * hd..][..hd].copy_from_slice(&yrow);
            }
        }
    }
    (y, lse, dqkv)
}

/// Largest error relative to the largest reference magnitude, over the
/// entries `pick` selects; fails on an entry left unset. The magnitude is
/// floored at 1e-4 (inputs are of order one), so a gradient that is zero in
/// exact arithmetic, as with a single position, is held to 1e-4 · tolerance.
fn max_rel(got: &[u16], want: &[f64], pick: impl Fn(usize) -> bool) -> f64 {
    let idx: Vec<usize> = (0..want.len()).filter(|&i| pick(i)).collect();
    let scale = idx.iter().fold(0f64, |s, &i| s.max(want[i].abs())).max(1e-4);
    idx.iter()
        .map(|&i| {
            assert_ne!(got[i], UNSET, "entry {i} was not written");
            assert!(value(got[i]).is_finite(), "entry {i} is nonfinite");
            (value(got[i]) - want[i]).abs() / scale
        })
        .fold(0.0, f64::max)
}

/// Random BF16 `qkv` (queries scaled by `sharp`) and `dy`, as bits and values.
fn inputs(rng: &mut Rng, s: Shape, d: usize, sharp: f64) -> (Vec<u16>, Vec<f64>, Vec<u16>, Vec<f64>) {
    let n = s.batch * s.ctx;
    let qkv: Vec<u16> = (0..n * 3 * d).map(|i| bits(((2.0 * rng.f64() - 1.0) * if i % (3 * d) < d { sharp } else { 1.0 }) as f32)).collect();
    let dy: Vec<u16> = (0..n * d).map(|_| bits((2.0 * rng.f64() - 1.0) as f32)).collect();
    let (qv, dv) = (qkv.iter().map(|&b| value(b)).collect(), dy.iter().map(|&b| value(b)).collect());
    (qkv, qv, dy, dv)
}

/// Interior holes and prefix holes, including entirely masked early tiles.
fn random_holes(rng: &mut Rng, s: Shape) -> Vec<u32> {
    let mut holes = Vec::with_capacity(2 * s.batch * s.ctx);
    for _ in 0..s.batch {
        for i in 0..s.ctx as u64 {
            let (lo, hi) = if i > 0 && i.is_multiple_of(3) { (0, i) } else if i < 2 || rng.below(2) == 0 { (0, 0) } else {
                let lo = 1 + rng.below(i - 1);
                (lo, lo + rng.below(i - lo + 1))
            };
            holes.extend([lo as u32, hi as u32]);
        }
    }
    holes
}

/// Runs one case, with random holes when `holes`, and checks every output
/// against the FP64 reference.
fn check(stream: &Arc<CudaStream>, hd: usize, s: Shape, sharp: f64, seed: u64, holes: bool) {
    let d = s.heads * hd;
    let att = Attention::new(stream.clone(), hd, holes).unwrap();
    let mut rng = Rng::new(seed);
    let (qkv, qv, dy, dv) = inputs(&mut rng, s, d, sharp);
    let holes = if holes { random_holes(&mut rng, s) } else { Vec::new() };
    let r = run(stream, &att, s, d, &qkv, &dy, &holes);
    let (y, lse, dqkv) = reference(s, hd, &qv, &dv, &holes);
    let ey = max_rel(&r.y, &y, |_| true);
    assert!(r.lse.iter().all(|x| x.is_finite()), "nonfinite log-sum-exp");
    let el = r.lse.iter().zip(&lse).map(|(g, w)| (f64::from(*g) - w).abs()).fold(0.0, f64::max);
    let part = |p: usize| max_rel(&r.dqkv, &dqkv, |i| (i % (3 * d)) / d == p);
    let (eq, ek, ev) = (part(0), part(1), part(2));
    eprintln!("hd {hd} {s:?} sharp {sharp} holes {}: y {ey:.2e} lse {el:.2e} dq {eq:.2e} dk {ek:.2e} dv {ev:.2e}", !holes.is_empty());
    assert!(ey < 1e-2, "y error {ey}");
    assert!(el < 1e-4, "lse error {el}");
    for (name, e) in [("dq", eq), ("dk", ek), ("dv", ev)] {
        assert!(e < 1e-2, "{name} error {e}");
    }
}

#[test]
fn every_head_dimension_matches_fp64_attention() {
    let _device = device_lock();
    let Some(stream) = stream() else { return };
    for (i, hd) in [16, 32, 64, 128].into_iter().enumerate() {
        check(&stream, hd, Shape { batch: 2, ctx: 150, heads: 3 }, 1.0, 7 + i as u64, false);
    }
}

#[test]
fn whole_tiles_sharp_scores_and_one_position_match_fp64_attention() {
    let _device = device_lock();
    let Some(stream) = stream() else { return };
    check(&stream, 64, Shape { batch: 1, ctx: 256, heads: 2 }, 6.0, 11, false);
    check(&stream, 64, Shape { batch: 3, ctx: 1, heads: 4 }, 1.0, 13, false);
    check(&stream, 32, Shape { batch: 2, ctx: 65, heads: 1 }, 3.0, 17, false);
}

#[test]
fn attention_holes_match_fp64_attention() {
    let _device = device_lock();
    let Some(stream) = stream() else { return };
    for (i, hd) in [32, 64].into_iter().enumerate() {
        check(&stream, hd, Shape { batch: 2, ctx: 150, heads: 3 }, 2.0, 23 + i as u64, true);
    }
    check(&stream, 64, Shape { batch: 1, ctx: 256, heads: 2 }, 6.0, 29, true);
}

#[test]
fn forward_and_backward_are_bitwise_reproducible() {
    let _device = device_lock();
    let Some(stream) = stream() else { return };
    let (hd, s) = (64, Shape { batch: 4, ctx: 512, heads: 12 });
    let d = s.heads * hd;
    let att = Attention::new(stream.clone(), hd, false).unwrap();
    let (qkv, _, dy, _) = inputs(&mut Rng::new(19), s, d, 2.0);
    let (a, b) = (run(&stream, &att, s, d, &qkv, &dy, &[]), run(&stream, &att, s, d, &qkv, &dy, &[]));
    assert!(a.y == b.y && a.dqkv == b.dqkv);
    assert!(a.lse.iter().zip(&b.lse).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(!a.dqkv.contains(&UNSET) && !a.y.contains(&UNSET));
}
