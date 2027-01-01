// SPDX-License-Identifier: Apache-2.0
//! Certified risk control of placements: Learn then Test (Angelopoulos,
//! Bates, Candès, Jordan and Lei, arXiv:2110.01052) over one threshold.
//! A placer descends from the root while the score of the best child stays
//! at or above the threshold λ. A placement is wrong when its subject is
//! neither the gold subject nor an ancestor of it. Along one path a wrong
//! subject has only wrong descendants, so each document has one error
//! threshold, the lowest score on its path down to its first wrong subject,
//! and it is wrong exactly when λ is at most that. Thresholds are tested in
//! a fixed sequence from the strictest down; a threshold passes when, for
//! every group, the exact binomial p-value of "the error exceeds the group's
//! α" is at most δ divided by the number of groups. The last threshold that
//! passes is certified: with probability at least 1 − δ over the calibration
//! documents, every group's error is at most its α.

use crate::subjects::Hierarchy;
use crate::Result;

/// Thresholds are per mille, from 1000 (nothing placed) down to 0.
const GRID: u32 = 1000;

/// A calibration document: its gold subject, the greedy path of the placer
/// with the score of each step, and the groups it belongs to.
#[derive(Debug, Clone)]
pub struct Calibrated {
    pub gold: usize,
    pub path: Vec<(usize, f32)>,
    pub groups: Vec<usize>,
}

/// A group of calibration documents and its bound on the error, per mille.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub name: String,
    pub alpha_per_mille: u32,
}

/// The certified threshold, and per group its documents and errors there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Certificate {
    pub threshold_per_mille: u32,
    pub documents: Vec<u64>,
    pub errors: Vec<u64>,
    /// Documents placed below the root.
    pub placed: u64,
}

/// P(X ≤ k) for X ~ Binomial(n, p), summed in log space.
pub(crate) fn binomial_cdf(n: u64, k: u64, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    let (lp, lq) = (p.ln(), (-p).ln_1p());
    let mut log_term = n as f64 * lq;
    let mut log_sum = log_term;
    for i in 0..k {
        log_term += ((n - i) as f64).ln() - ((i + 1) as f64).ln() + lp - lq;
        let (hi, lo) = if log_sum > log_term { (log_sum, log_term) } else { (log_term, log_sum) };
        log_sum = hi + (lo - hi).exp().ln_1p();
    }
    log_sum.exp().min(1.0)
}

fn scaled(score: f32) -> u32 {
    (f64::from(score.clamp(0.0, 1.0)) * f64::from(GRID)).floor() as u32
}

/// The placement of a path under threshold λ per mille: the deepest step
/// whose score and every earlier one's reach λ; None for unplaced.
pub fn placement(path: &[(usize, f32)], threshold_per_mille: u32) -> Option<usize> {
    path.iter().take_while(|(_, s)| scaled(*s) >= threshold_per_mille).last().map(|&(n, _)| n)
}

/// Certifies a threshold on `items`, or None when even the strictest
/// placement cannot be certified.
pub fn certify(h: &Hierarchy, items: &[Calibrated], groups: &[Group], delta: f64) -> Result<Option<Certificate>> {
    let g = groups.len();
    if g == 0 || !(0.0..1.0).contains(&delta) || groups.iter().any(|x| !(1..1000).contains(&x.alpha_per_mille)) {
        return Err("certification needs groups with an error bound of 1..999 per mille and 0 <= delta < 1".into());
    }
    if items.iter().any(|i| i.groups.iter().any(|&x| x >= g) || i.gold >= h.parent.len() || i.path.iter().any(|&(n, _)| n >= h.parent.len())) {
        return Err("a calibration document names an unknown group or subject".into());
    }
    let mut documents = vec![0u64; g];
    // errors_at[k][group]: documents whose error threshold is k per mille.
    let mut wrong_at = vec![vec![0u64; g]; GRID as usize + 1];
    let mut placed_at = vec![0u64; GRID as usize + 1];
    for item in items {
        item.groups.iter().for_each(|&i| documents[i] += 1);
        if let Some(&(_, first)) = item.path.first() {
            placed_at[scaled(first) as usize] += 1;
        }
        let mut lowest = GRID;
        for &(node, score) in &item.path {
            lowest = lowest.min(scaled(score));
            if !h.is_ancestor_or_self(node, item.gold) {
                item.groups.iter().for_each(|&i| wrong_at[lowest as usize][i] += 1);
                break;
            }
        }
    }
    let (mut errors, mut placed, mut certified) = (vec![0u64; g], 0u64, None);
    for k in (0..=GRID).rev() {
        placed += placed_at[k as usize];
        errors.iter_mut().zip(&wrong_at[k as usize]).for_each(|(e, w)| *e += w);
        let passes = groups.iter().enumerate().all(|(i, group)| {
            binomial_cdf(documents[i], errors[i], f64::from(group.alpha_per_mille) / 1000.0) <= delta / g as f64
        });
        if !passes {
            break;
        }
        certified = Some(Certificate { threshold_per_mille: k, documents: documents.clone(), errors: errors.clone(), placed });
    }
    Ok(certified)
}
