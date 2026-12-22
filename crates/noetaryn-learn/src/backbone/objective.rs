// SPDX-License-Identifier: Apache-2.0
//! The multi-objective loss of one sequence and its gradients with respect
//! to each outer step's logits and exit gate. Per token, with exit
//! probabilities `p_j = λ_j Π_{i<j}(1 − λ_i)` (the last step takes the
//! remainder) and next-token losses `CE_j`:
//! `L = Σ_j p_j CE_j + η Σ_j p_j ln p_j + (μ / T) Σ_j CE_j`,
//! the exit-weighted loss, the negative exit entropy weighted by η, and
//! deep supervision of every step weighted by μ.

use serde::{Deserialize, Serialize};

use crate::training::IGNORE_TARGET;

/// Weights of the auxiliary terms (docs/architecture/BACKBONE.md).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    /// η: weight of the exit-entropy bonus.
    pub entropy: f64,
    /// μ: weight of deep supervision across outer steps.
    pub deep_supervision: f64,
}

/// Loss of one sequence: the full objective `value` (what the gradient
/// differentiates, times the loss scale) and the exit-weighted next-token
/// loss `nll` over `count` predictions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loss {
    pub value: f64,
    pub nll: f64,
    pub count: usize,
}

/// Exit probabilities of one token from its gates `λ_0..λ_{T−1}`.
pub(super) fn exits(lambda: &[f64]) -> Vec<f64> {
    let mut rest = 1.0;
    let last = lambda.len() - 1;
    lambda
        .iter()
        .enumerate()
        .map(|(j, &l)| {
            let p = if j == last { rest } else { rest * l };
            rest *= 1.0 - l;
            p
        })
        .collect()
}

/// Softmax of `row` in place; returns `−ln softmax[target]`.
fn cross_entropy(row: &mut [f64], target: usize) -> f64 {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = row.iter_mut().map(|r| {
        *r = (*r - max).exp();
        *r
    }).sum();
    for r in row.iter_mut() {
        *r /= sum;
    }
    -row[target].max(1e-300).ln()
}

/// Evaluates the objective for `logits[j]` (`rows × vocab`) and gates
/// `lambda[j]` (`rows`). With `grad`, `logits` are replaced by their
/// gradients and the returned vector holds the gate gradients.
pub(super) fn objective(logits: &mut [Vec<f64>], lambda: &[Vec<f64>], targets: &[u32], scale: f64, w: Objective, grad: bool) -> (Loss, Vec<Vec<f64>>) {
    let steps = logits.len();
    let vocab = logits[0].len() / targets.len();
    let mut loss = Loss { value: 0.0, nll: 0.0, count: 0 };
    let mut dlambda = vec![vec![0.0; targets.len()]; steps];
    let mut ce = vec![0.0; steps];
    for (t, &target) in targets.iter().enumerate() {
        if target == IGNORE_TARGET {
            for l in logits.iter_mut() {
                l[t * vocab..(t + 1) * vocab].fill(0.0);
            }
            continue;
        }
        let gates: Vec<f64> = lambda.iter().map(|l| l[t]).collect();
        let p = exits(&gates);
        for (j, l) in logits.iter_mut().enumerate() {
            ce[j] = cross_entropy(&mut l[t * vocab..(t + 1) * vocab], target as usize);
        }
        let entropy: f64 = p.iter().map(|&q| q * q.max(1e-300).ln()).sum();
        let nll: f64 = p.iter().zip(&ce).map(|(q, c)| q * c).sum();
        loss.nll += nll;
        loss.value += scale * (nll + w.entropy * entropy + w.deep_supervision / steps as f64 * ce.iter().sum::<f64>());
        loss.count += 1;
        if !grad {
            continue;
        }
        for (j, l) in logits.iter_mut().enumerate() {
            let k = scale * (p[j] + w.deep_supervision / steps as f64);
            let row = &mut l[t * vocab..(t + 1) * vocab];
            row[target as usize] -= 1.0;
            for r in row.iter_mut() {
                *r *= k;
            }
        }
        let dp: Vec<f64> = (0..steps).map(|j| scale * (ce[j] + w.entropy * (p[j].max(1e-300).ln() + 1.0))).collect();
        for k in 0..steps.saturating_sub(1) {
            let reach: f64 = (0..k).map(|i| 1.0 - gates[i]).product();
            let mut later = 0.0;
            for j in k + 1..steps {
                let own = if j + 1 == steps { 1.0 } else { gates[j] };
                let others: f64 = (0..j).filter(|&i| i != k).map(|i| 1.0 - gates[i]).product();
                later += dp[j] * own * others;
            }
            dlambda[k][t] = dp[k] * reach - later;
        }
    }
    (loss, dlambda)
}

/// Each token's inference exit: the first outer step whose cumulative exit
/// probability reaches `threshold`.
pub(super) fn exit_steps(lambda: &[Vec<f64>], threshold: f64) -> Vec<usize> {
    (0..lambda[0].len())
        .map(|t| {
            let gates: Vec<f64> = lambda.iter().map(|l| l[t]).collect();
            let mut cumulative = 0.0;
            exits(&gates).iter().position(|&q| {
                cumulative += q;
                cumulative >= threshold
            }).unwrap_or(gates.len() - 1)
        })
        .collect()
}
