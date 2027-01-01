// SPDX-License-Identifier: Apache-2.0
//! The chunkwise recurrence and its adjoint equal the sequential ones.

use super::chunked::{recur_chunked, recur_chunked_backward};
use super::recurrence::{recur, recur_backward, Inputs};
use crate::support::rng::Rng;
use crate::support::worst::max_error;

/// Sequences of 20 rows built as isolated trace steps build them: the
/// steps of one trace continue from row 4, later ones from row 15, and the
/// second sequence starts a new chain at row 8.
fn chains(seqs: usize) -> Vec<Option<usize>> {
    let mut pred = Vec::new();
    for s in 0..seqs {
        let base = s * 20;
        for t in 0..20 {
            pred.push(match t {
                0 | 19 => None,
                8 if s == 1 => None,
                9 | 13 => Some(base + 4),
                17 | 18 => Some(base + 15),
                _ => Some(base + t - 1),
            });
        }
    }
    pred
}

struct Draw {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    erase: Vec<f64>,
    write: Vec<f64>,
    alpha: Vec<f64>,
    dout: Vec<f64>,
}

impl Draw {
    fn new(rows: usize, (heads, kd, vd): (usize, usize, usize), seed: u64) -> Self {
        let mut rng = Rng::stream(seed, "chunked");
        let mut draw = |n: usize, lo: f64, hi: f64| (0..n).map(|_| lo + (hi - lo) * rng.f64()).collect::<Vec<f64>>();
        let (nk, nv) = (rows * heads * kd, rows * heads * vd);
        Draw { q: draw(nk, -1.0, 1.0), k: draw(nk, -1.0, 1.0), erase: draw(nk, 0.0, 1.0), alpha: draw(nk, 0.05, 1.0), v: draw(nv, -1.0, 1.0), write: draw(nv, 0.0, 1.0), dout: draw(nv, -1.0, 1.0) }
    }

    fn inputs(&self) -> Inputs<'_> {
        Inputs { q: &self.q, k: &self.k, v: &self.v, erase: &self.erase, write: &self.write, alpha: &self.alpha }
    }
}

/// The sequential recurrence and its adjoint (the device's reference):
/// the outputs and the gradients of q, k, v, the erase gate, the write gate
/// and α.
pub(crate) fn sequential(x: [&[f64]; 6], dout: &[f64], pred: &[Option<usize>], dims: (usize, usize, usize)) -> (Vec<f64>, [Vec<f64>; 6]) {
    let x = Inputs { q: x[0], k: x[1], v: x[2], erase: x[3], write: x[4], alpha: x[5] };
    let (out, states) = recur(&x, pred, dims.0, dims.1, dims.2);
    let g = recur_backward(dout, &x, &states, pred, dims);
    (out, [g.q, g.k, g.v, g.erase, g.write, g.alpha])
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    max_error(a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + x.abs())))
}

#[test]
fn chunkwise_recurrence_equals_the_sequential_one() {
    let dims = (2, 5, 3);
    let pred = chains(3);
    let d = Draw::new(pred.len(), dims, 21);
    let x = d.inputs();
    let (out, states) = recur(&x, &pred, dims.0, dims.1, dims.2);
    for chunk in [1, 2, 3, 7, 16, 64] {
        let (c_out, c_states) = recur_chunked(&x, &pred, dims, chunk);
        assert!(worst(&out, &c_out) < 1e-12, "chunk {chunk}: outputs differ by {}", worst(&out, &c_out));
        assert!(worst(&states, &c_states) < 1e-12, "chunk {chunk}: states differ by {}", worst(&states, &c_states));
    }
}

#[test]
fn chunkwise_adjoint_equals_the_sequential_one() {
    let dims = (2, 4, 3);
    let pred = chains(2);
    let d = Draw::new(pred.len(), dims, 22);
    let x = d.inputs();
    let (_, states) = recur(&x, &pred, dims.0, dims.1, dims.2);
    let want = recur_backward(&d.dout, &x, &states, &pred, dims);
    for chunk in [1, 2, 3, 5, 16, 64] {
        let got = recur_chunked_backward(&d.dout, &x, &pred, dims, chunk);
        for (name, a, b) in [("q", &want.q, &got.q), ("k", &want.k, &got.k), ("v", &want.v, &got.v), ("erase", &want.erase, &got.erase), ("write", &want.write, &got.write), ("alpha", &want.alpha, &got.alpha)] {
            assert!(worst(a, b) < 1e-11, "chunk {chunk}: d{name} differs by {}", worst(a, b));
        }
    }
}
