// SPDX-License-Identifier: Apache-2.0
//! The chunkwise recurrence equals the sequential one.

use super::chunked::recur_chunked;
use super::recurrence::{recur, Inputs};
use crate::support::rng::Rng;

#[test]
fn chunkwise_recurrence_equals_the_sequential_one() {
    let (heads, kd, vd) = (2, 5, 3);
    let mut rng = Rng::stream(21, "chunked");
    // Sequences of twelve tokens; the last four branch back to token 5 of
    // their sequence, as isolated trace steps do, and one sequence starts
    // a second chain at token 8.
    let mut pred = Vec::new();
    for s in 0..3 {
        let base = s * 16;
        for t in 0..16 {
            pred.push(match t {
                0 => None,
                12 => Some(base + 5),
                8 if s == 1 => None,
                _ => Some(base + t - 1),
            });
        }
    }
    let rows = pred.len();
    let mut draw = |n: usize, lo: f64, hi: f64| (0..n).map(|_| lo + (hi - lo) * rng.f64()).collect::<Vec<f64>>();
    let (q, k, erase, alpha) = (draw(rows * heads * kd, -1.0, 1.0), draw(rows * heads * kd, -1.0, 1.0), draw(rows * heads * kd, 0.0, 1.0), draw(rows * heads * kd, 0.05, 1.0));
    let (v, write) = (draw(rows * heads * vd, -1.0, 1.0), draw(rows * heads * vd, 0.0, 1.0));
    let x = Inputs { q: &q, k: &k, v: &v, erase: &erase, write: &write, alpha: &alpha };
    let (out, states) = recur(&x, &pred, heads, kd, vd);
    for chunk in [1, 2, 3, 7, 16, 64] {
        let (c_out, c_states) = recur_chunked(&x, &pred, (heads, kd, vd), chunk);
        let worst = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs())).fold(0.0, f64::max);
        assert!(worst(&out, &c_out) < 1e-12, "chunk {chunk}: outputs differ by {}", worst(&out, &c_out));
        assert!(worst(&states, &c_states) < 1e-12, "chunk {chunk}: states differ by {}", worst(&states, &c_states));
    }
}

#[test]
fn chunkwise_adjoint_equals_the_sequential_one() {
    use super::chunked::recur_chunked_backward;
    use super::recurrence::recur_backward;
    let (heads, kd, vd) = (2, 4, 3);
    let mut rng = Rng::stream(22, "chunked-adjoint");
    let mut pred = Vec::new();
    for s in 0..2 {
        let base = s * 14;
        for t in 0..14 {
            pred.push(match t {
                0 => None,
                10 => Some(base + 4),
                _ => Some(base + t - 1),
            });
        }
    }
    let rows = pred.len();
    let mut draw = |n: usize, lo: f64, hi: f64| (0..n).map(|_| lo + (hi - lo) * rng.f64()).collect::<Vec<f64>>();
    let (q, k, erase, alpha) = (draw(rows * heads * kd, -1.0, 1.0), draw(rows * heads * kd, -1.0, 1.0), draw(rows * heads * kd, 0.0, 1.0), draw(rows * heads * kd, 0.05, 1.0));
    let (v, write, dout) = (draw(rows * heads * vd, -1.0, 1.0), draw(rows * heads * vd, 0.0, 1.0), draw(rows * heads * vd, -1.0, 1.0));
    let x = Inputs { q: &q, k: &k, v: &v, erase: &erase, write: &write, alpha: &alpha };
    let (_, states) = recur(&x, &pred, heads, kd, vd);
    let want = recur_backward(&dout, &x, &states, &pred, (heads, kd, vd));
    let worst = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs())).fold(0.0, f64::max);
    for chunk in [1, 2, 3, 5, 16] {
        let got = recur_chunked_backward(&dout, &x, &pred, (heads, kd, vd), chunk);
        for (name, a, b) in [("q", &want.q, &got.q), ("k", &want.k, &got.k), ("v", &want.v, &got.v), ("erase", &want.erase, &got.erase), ("write", &want.write, &got.write), ("alpha", &want.alpha, &got.alpha)] {
            assert!(worst(a, b) < 1e-11, "chunk {chunk}: d{name} differs by {}", worst(a, b));
        }
    }
}
